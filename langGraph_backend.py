from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import StateGraph , END , START
from dotenv import load_dotenv
from typing import TypedDict, Optional, List, Dict
from pydantic import BaseModel, Field
import duckdb
import pandas as pd
import sqlite3

load_dotenv()

class AskDBState(TypedDict):
    schema: dict
    user_json: list[dict]
    query: str
    # The above details will be given by user

    Intent_query: dict
    sql_query: str
    sql_executed: list[dict]
    query_executed: bool
    final_result: str
    visualization_config: dict

model = ChatOpenAI(model="gpt-4o-mini")

class IntentQueryOutput(BaseModel):
    metric: str = Field(..., description="The main metric to calculate, e.g., revenue, sales_count")
    entity: Optional[str] = Field(None, description="The main entity or grouping dimension, e.g., product, region")
    filters: Optional[Dict[str, str]] = Field(None, description="Filters or conditions applied to the query")
    time_range: Optional[str] = Field(None, description="Time range mentioned in the query, e.g., Q1 2024")
    tables: Optional[List[str]] = Field(None, description="Relevant tables in the schema")
    group_by: Optional[List[str]] = Field(None, description="Columns to group by")
    order_by: Optional[Dict[str, str]] = Field(None, description=" Sorting configuration, e.g. {'column': 'sales', 'direction': 'DESC'} ")
    limit: Optional[int] = Field(None, description=" Maximum number of rows to return ")
    output_format: Optional[str] = Field(None, description="Expected format of the output (table, chart, summary)")

class SQLExecuteOutput(BaseModel):
    status: bool
    result: List[Dict] = []
    error_message: Optional[str] = None

class VisualizationConfig(BaseModel):
    chart_type: str = Field(..., description="Type of chart (bar, line, pie, scatter, table)")
    x_axis: Optional[list[str]] = Field(None, description="Column for x-axis")
    y_axis: Optional[list[str]] = Field(None, description="Column for y-axis")
    title: Optional[str] = Field(None, description="Title of the chart")

def Intent_query(state: AskDBState):

    template = PromptTemplate(
        template = '''
        You are an AI assistant that extracts structured intent for SQL query generation.
        Given a user question about a database, identify:
        - What metric or KPI to compute
        - Which entity or grouping to use
        - Any filters or time ranges
        - Relevant tables or joins
        - Grouping, sorting, and limit preferences
        - Output format (table, chart, etc.)

        Here is the user-query: {query}
''',
        input_variables=['query']
)
    
    prompt = template.invoke({'query': state['query']})

    structured_model = model.with_structured_output(IntentQueryOutput)
    result = structured_model.invoke(prompt)
    
    return {'Intent_query': result}


def sql_generator(state: AskDBState):
    """ Generate Sql-query based on given query , intended query and from the given schema  """

    template2 = PromptTemplate(
        template= """
        You are an expert SQL query generator.
    Given the database schema and user intent, generate a valid SQL query.

    Schema:
    {schema}

    User request:
    {user_query}

    Parsed Intent:
    {parsed_intent}

    Rules:
    - Always use correct table and column names from the schema.
    - Add WHERE clauses or GROUP BY based on filters or dimensions.
    - Limit results to 10 rows unless specified.
    - Do not hallucinate columns.
    - Return only the SQL code block.
""",

    input_variables=['schema', 'user_query', 'parsed_intent']
)
    
    prompt = template2.invoke({'schema':state['schema'] , 'user_query': state['query'] , 'parsed_intent':state['Intent_query']})

    result = model.invoke(prompt)
    return {'sql_query': result.content}

def sql_execute(state: AskDBState):

    try:
        df = pd.DataFrame(state["user_json"])

        con = duckdb.connect(database=":memory:")
        con.register("df", df)
        con.execute("CREATE TABLE user_table AS SELECT * FROM df")

        sql_query = state["sql_query"]
        sql_query = sql_query.replace("```sql", "").replace("```", "").strip()

        tables = []
        schema = state.get("schema", {})

        if isinstance(schema, dict):
            tables = schema.get("tables", [])

        elif isinstance(schema, list):
            tables = schema

        for table in tables:
            if isinstance(table, dict) and "name" in table:
                sql_query = sql_query.replace(table["name"], "user_table")

        result_df = con.execute(sql_query).fetchdf()

        result = SQLExecuteOutput(status=True, result=result_df.to_dict(orient="records"), error_message=None)

    except Exception as e:
        result = SQLExecuteOutput( status=False, result=[], error_message=str(e))

    return { "sql_executed": result.model_dump(), "query_executed": result.status }

def summarizer(state: AskDBState):
    template = PromptTemplate(
        template = '''
        You are a concise business analyst. Given the user's original question and the query result (JSON list of rows), produce an answer that a non-technical user can understand and also include key numeric evidence.

        Do the following exactly:
        -Short Answer — begin with a one-line direct answer to the user's question (this is what will be shown to the user).
        -Follow-up Suggestion — suggest one concise follow-up question the user may want to ask (optional).

        Use numbers exactly as in the query result. If the result is empty, say so and suggest how to fix it (e.g., "no rows returned — check time range or column names").

        User query:
        {user_query}

        Query result (JSON):
        {query_result}
''',
    input_variables=['user_query', 'query_result']
)
    
    prompt = template.invoke({'user_query': state['query'] , 'query_result': state['sql_executed']['result']})
    result = model.invoke(prompt)
    return {'final_result': result.content}


def visualizer(state: AskDBState):

    template = PromptTemplate(
        template = '''
        You are a data visualization planner.
        Given structured query results, choose the best visualization type
        (bar, line, pie, scatter, table) and output a chart configuration JSON.

        Input data:
        {query_result}
''',
    input_variables=['query_result']
    )

    prompt = template.invoke({'query_result': state['sql_executed']})

    model_st = model.with_structured_output(VisualizationConfig)
    result = model_st.invoke(prompt)
    return {'visualization_config': result}



graph = StateGraph(AskDBState)

# Nodes
graph.add_node('Intent_query' , Intent_query)
graph.add_node('sql_gen' , sql_generator)
graph.add_node('sql_execute' , sql_execute)
graph.add_node('summarizer', summarizer)
graph.add_node('visualizer', visualizer)

# Edges
graph.add_edge(START , 'Intent_query')
graph.add_edge('Intent_query' , 'sql_gen')
graph.add_edge('sql_gen', 'sql_execute')
graph.add_edge('sql_execute', 'summarizer')
graph.add_edge('summarizer', 'visualizer')
graph.add_edge('visualizer', END)

conn = sqlite3.connect(database='AskDB.db', check_same_thread=False)
checkpointer = SqliteSaver(conn=conn)

workflow = graph.compile(checkpointer=checkpointer)