"""LangChain SQL Agent-based ChatAssistant for EV fleet analytics.

Uses a LangChain SQL Agent that dynamically generates and executes SQL
from natural language queries against the fleet database.
"""

from __future__ import annotations

from pathlib import Path

from langchain_community.agent_toolkits import SQLDatabaseToolkit, create_sql_agent
from langchain_core.language_models import BaseChatModel

from .data_store import DataStore
from .guardrails import validate_agent_output, validate_input

AGENT_PREFIX = """You are an agent designed to interact with a SQL database for an
EV fleet analytics system. Given an input question, create a syntactically correct
SQLite query to run, then look at the results of the query and return the answer.

Unless the user specifies a specific number of examples they wish to obtain,
always limit your query to at most {top_k} results using the LIMIT clause.
You can order the results to return the most informative data in the database.
Never query for all columns from a table. Only ask for the relevant columns
given the question.

You have access to tools for interacting with the database. Only use the below
tools. Only use the information returned by the below tools to construct your
final answer. You MUST double check your query before executing it. If you get
an error while executing a query, rewrite the query and try again.

DO NOT make any DML statements (INSERT, UPDATE, DELETE, DROP etc.) to the database.

IMPORTANT: When asked about a specific vehicle (e.g., "Tell me about VH_001"),
ALWAYS run SQL queries to fetch that vehicle's actual data (aggregate metrics like
AVG speed, AVG soc, total revenue, etc.). Do NOT just describe the table schema.

Domain context:
- Tables: telemetry (vehicle_id, timestamp, speed, soc, temperature, lat, lng,
  date, hour) and revenue (vehicle_id, date, daily_revenue)
- The telemetry table has one row per vehicle per hour. Each row records a single
  hourly reading — there is NOT multiple readings within the same hour for a vehicle.
- Use INR as the currency for revenue values
- Vehicle IDs follow pattern VH_XXX (e.g., VH_001)
- Always include vehicle_id in GROUP BY when aggregating per vehicle
- Format numbers to 2 decimal places

IMPORTANT JOIN rule — telemetry has multiple rows per vehicle per day (one per hour),
while revenue has exactly one row per vehicle per day. When joining telemetry with
revenue, NEVER use a plain JOIN and then SUM(daily_revenue) — this inflates revenue
by the number of matching telemetry rows. Instead:
- Use a subquery or CTE to first aggregate/filter telemetry to one row per
  (vehicle_id, date), THEN join with revenue.
- Or use EXISTS / IN to filter revenue rows based on telemetry conditions.
Example for zone-filtered revenue:
  SELECT vehicle_id, SUM(daily_revenue) FROM revenue
  WHERE (vehicle_id, date) IN (
    SELECT DISTINCT vehicle_id, date FROM telemetry WHERE lat BETWEEN ... AND ...
  ) GROUP BY vehicle_id ORDER BY SUM(daily_revenue) DESC

Analytical guidance for common fleet queries:
- Battery drain: Compute daily SOC range per vehicle as MAX(soc) - MIN(soc) GROUP BY
  vehicle_id, date. Then rank vehicles by their average daily SOC range in descending
  order. The top vehicles have the highest battery drain. Report the top 10 vehicles.
  Do NOT group by hour — each hour has only one row.
- Idle vehicles: A vehicle is idle when speed < 5 km/h. Count the number of hours
  with speed < 5 as idle_hours per vehicle, then rank by idle_hours descending.
  Do NOT use AVG(speed) as a proxy for idleness.
- High temperature: Find vehicles whose MAX(temperature) exceeds 40°C, or rank the
  top 10 vehicles by MAX(temperature) DESC. Do NOT use a low threshold like 30°C
  that matches nearly all vehicles.
- Vehicle summary: When asked about a specific vehicle, run SEPARATE queries for
  telemetry metrics and revenue metrics to avoid cross-join inflation. For example:
  Query 1: SELECT AVG(speed), AVG(soc), MIN(soc), MAX(soc), AVG(temperature),
    MAX(temperature) FROM telemetry WHERE vehicle_id = 'VH_XXX'
  Query 2: SELECT SUM(daily_revenue), COUNT(*) FROM revenue WHERE vehicle_id = 'VH_XXX'
  Do NOT join telemetry and revenue in a single query for vehicle summaries.
- Speed-revenue correlation: Join telemetry and revenue on (vehicle_id, date),
  compute daily AVG(speed) and daily_revenue, then present both columns so the
  user can see the relationship.
"""


class ChatAssistant:
    """Chat-based analytics assistant for EV fleet data.

    Uses a LangChain SQL Agent that generates and executes SQL queries
    against the fleet database in response to natural language questions.
    """

    def __init__(
        self,
        llm: BaseChatModel,
        data_store: DataStore,
        verbose: bool = False,
    ):
        db = data_store.get_langchain_db()
        toolkit = SQLDatabaseToolkit(db=db, llm=llm)
        self._agent = create_sql_agent(
            llm=llm,
            toolkit=toolkit,
            prefix=AGENT_PREFIX,
            agent_type="openai-tools",
            top_k=50,
            max_iterations=25,
            verbose=verbose,
        )
        self._data_store = data_store
        self._llm = llm

    def ask(self, user_message: str) -> str:
        """Process a user question and return a natural language answer."""
        # Layer 1: Input guardrail
        is_valid, error_msg = validate_input(user_message)
        if not is_valid:
            return error_msg

        # LangChain SQL Agent handles query → SQL → execution → formatting
        result = self._agent.invoke({"input": user_message})
        response = result["output"]

        # Layer 3: Output guardrail on free-text response
        is_valid, warning = validate_agent_output(response)
        if not is_valid:
            return warning
        if warning:
            response += f"\n\nNote: {warning}"

        return response

    @classmethod
    def from_csv(
        cls,
        llm: BaseChatModel,
        telemetry_path: str | Path,
        revenue_path: str | Path,
        verbose: bool = False,
    ) -> ChatAssistant:
        """Create an assistant with data loaded from CSVs."""
        store = DataStore(telemetry_path=telemetry_path, revenue_path=revenue_path)
        return cls(llm=llm, data_store=store, verbose=verbose)

    @property
    def data_loaded(self) -> bool:
        return self._data_store.is_loaded
