import asyncio
import inspect
import json
import os
import re
from pathlib import Path
from typing import List, Literal, Optional

import aiosqlite
import gradio as gr
import requests
from langchain.agents import create_agent
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

# ------------------------------------------------------------------------------
# Environment & Optional LangSmith Configuration (Secrets come from env vars)
# ------------------------------------------------------------------------------
if os.environ.get("LANGCHAIN_API_KEY"):
    os.environ["LANGSMITH_API_KEY"] = os.environ["LANGCHAIN_API_KEY"]
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ.setdefault("LANGCHAIN_PROJECT", "MSAI-633-Project5-Deployed")
    os.environ.setdefault("LANGSMITH_PROJECT", "MSAI-633-Project5-Deployed")


def extract_text(content) -> str:
    """Normalize Gemini content blocks into a single string."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            else:
                parts.append(str(item))
        return "\n".join(p for p in parts if p).strip()
    return str(content)


def init_gemini_model(candidates: list[str]) -> tuple[ChatGoogleGenerativeAI, str]:
    """Initialize the first available Gemini model from candidates."""
    last_error = None
    for name in candidates:
        try:
            model = ChatGoogleGenerativeAI(model=name)
            _ = extract_text(model.invoke("Reply with OK.").content)
            return model, name
        except Exception as exc:
            last_error = exc
            continue
    raise RuntimeError(f"Could not initialize any Gemini model from {candidates}: {last_error}")


async def ainvoke_with_retry(runnable, payload, config=None, max_retries: int = 5, base_delay: float = 4.0):
    """Invoke a LangChain/LangGraph runnable with exponential backoff on 429/503 errors."""
    last_err = None
    for attempt in range(max_retries):
        try:
            if config is not None:
                return await runnable.ainvoke(payload, config=config)
            return await runnable.ainvoke(payload)
        except Exception as exc:
            last_err = exc
            msg = str(exc).lower()
            is_retryable = any(
                tok in msg
                for tok in [
                    "429",
                    "503",
                    "resource_exhausted",
                    "quota",
                    "rate",
                    "timeout",
                    "unavailable",
                    "overloaded",
                    "high demand",
                ]
            )
            if not is_retryable or attempt == max_retries - 1:
                raise
            await asyncio.sleep(base_delay * (2 ** attempt))
    raise last_err


# ------------------------------------------------------------------------------
# Lightweight Persistent JSON Memory Store (for Free CPU HF Spaces)
# ------------------------------------------------------------------------------
MEMORY_FILE = Path("/tmp/pantrypal_hf_memories.json")
CHECKPOINT_DB = "/tmp/pantrypal_hf_checkpoints.sqlite"


def _load_memory_db() -> dict:
    if MEMORY_FILE.exists():
        try:
            return json.loads(MEMORY_FILE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save_memory_db(data: dict) -> None:
    MEMORY_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")


# ------------------------------------------------------------------------------
# Schemas & Perception
# ------------------------------------------------------------------------------
class MealRequestState(BaseModel):
    available_ingredients: List[str] = Field(default_factory=list)
    dietary_restrictions: List[str] = Field(default_factory=list)
    desired_meal_type: Optional[str] = Field(default=None)
    unclear_fields: List[str] = Field(default_factory=list)


class MemoryFact(BaseModel):
    key: str
    category: Literal["allergies_and_diet", "preferences", "kitchen_profile", "saved_recipes"]
    content: str


class MemoryExtraction(BaseModel):
    facts: List[MemoryFact] = Field(default_factory=list)


class PlanStep(BaseModel):
    step_number: int
    assigned_agent: Literal["recipe_specialist_agent", "culinary_tips_agent", "measurement_converter_agent"]
    task_description: str


class Plan(BaseModel):
    rationale: str
    steps: List[PlanStep] = Field(default_factory=list)


class ReflexionEval(BaseModel):
    reasoning: str
    score: int = Field(ge=1, le=5)
    passed: bool


class SelfReflection(BaseModel):
    lesson_learned: str
    revision_plan: str


class AppState(BaseModel):
    goal: str
    user_id: str = "guest_user"
    perceived_request: Optional[MealRequestState] = None
    newly_saved_memories: List[str] = Field(default_factory=list)
    user_memories_context: Optional[str] = None
    plan: Optional[Plan] = None
    current_step_index: int = 0
    completed_tasks: List[str] = Field(default_factory=list)
    final_output: Optional[str] = None
    pending_step_output: Optional[str] = None
    reflexion_attempts: int = 0
    reflexion_score: Optional[int] = None
    reflexion_passed: bool = True
    reflexion_feedback: Optional[str] = None
    reflexion_history: List[str] = Field(default_factory=list)


# ------------------------------------------------------------------------------
# Culinary Tools
# ------------------------------------------------------------------------------
@tool
def search_recipe_tips(query: str) -> str:
    """Search the web for cooking tips, ingredient substitutions, or dietary adaptations."""
    try:
        return DuckDuckGoSearchRun().run(query)
    except Exception as exc:
        return (
            f"Fallback tip for '{query}': Use olive oil, silken tofu, or nutritional yeast "
            f"for dairy-free/vegan swaps. ({exc})"
        )


@tool
def convert_measurement_units(value: float, from_unit: str, to_unit: str) -> str:
    """Convert cooking measurements. Supported units: 'cups', 'grams', 'oz', 'ml', 'tbsp', 'tsp'."""
    conversions = {
        "cups_to_grams": 236.588,
        "grams_to_cups": 1.0 / 236.588,
        "oz_to_ml": 29.5735,
        "ml_to_oz": 1.0 / 29.5735,
        "tbsp_to_tsp": 3.0,
        "tsp_to_tbsp": 1.0 / 3.0,
        "cups_to_tbsp": 16.0,
        "tbsp_to_cups": 1.0 / 16.0,
        "oz_to_grams": 28.3495,
        "grams_to_oz": 1.0 / 28.3495,
    }
    key = f"{from_unit.strip().lower()}_to_{to_unit.strip().lower()}"
    if key in conversions:
        return f"{value} {from_unit} is approximately {value * conversions[key]:.2f} {to_unit}."
    return f"ERROR: Conversion from {from_unit} to {to_unit} is not supported."


@tool
def get_recipe_from_mealdb(query: str) -> str:
    """Fetch a canonical recipe and instructions from TheMealDB by meal name (e.g., 'Arrabiata')."""
    try:
        url = f"https://www.themealdb.com/api/json/v1/1/search.php?s={query}"
        resp = requests.get(url, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        if data and data.get("meals"):
            meal = data["meals"][0]
            ings = []
            for i in range(1, 21):
                ing = (meal.get(f"strIngredient{i}") or "").strip()
                meas = (meal.get(f"strMeasure{i}") or "").strip()
                if ing:
                    ings.append(f"{meas} {ing}".strip())
            return (
                f"Recipe: {meal['strMeal']} (Category: {meal.get('strCategory', 'N/A')})\n"
                f"Ingredients: {', '.join(ings)}\n"
                f"Instructions: {meal['strInstructions']}"
            )
        return f"ERROR: No recipe found in TheMealDB for '{query}'."
    except Exception as exc:
        return f"ERROR: Failed fetching recipe for '{query}': {exc}"


# ------------------------------------------------------------------------------
# Lazy Multi-Agent Initialization (allows instant Gradio startup on port 7860)
# ------------------------------------------------------------------------------
try:
    import spaces
except ImportError:
    spaces = None

_runtime_bundle = None
_app_lock = None
_app_lock_loop = None

MAX_REFLEXION_RETRIES = 1


def retrieve_user_memories(user_id: str) -> str:
    db = _load_memory_db()
    user_mem = db.get(user_id, {})
    if not user_mem:
        return "None"
    return "\n".join(f"- ({k}) {v}" for k, v in user_mem.items())


def route_next(state: AppState):
    if not state.plan or state.current_step_index >= len(state.plan.steps):
        return "finish_node"
    return {
        "recipe_specialist_agent": "recipe_specialist_node",
        "culinary_tips_agent": "culinary_tips_node",
        "measurement_converter_agent": "measurement_converter_node",
    }.get(state.plan.steps[state.current_step_index].assigned_agent, "finish_node")


def route_reflexion(state: AppState):
    if not state.reflexion_passed and state.reflexion_attempts < MAX_REFLEXION_RETRIES:
        return "reflexion_reflector_node"
    return "commit_tips_step_node"


async def get_runtime():
    """Lazily initialize Gemini models, agents, SQLite checkpointer, and compiled LangGraph app."""
    global _runtime_bundle, _app_lock, _app_lock_loop
    running_loop = asyncio.get_running_loop()
    if _app_lock is None or _app_lock_loop is not running_loop:
        _app_lock = asyncio.Lock()
        _app_lock_loop = running_loop
    async with _app_lock:
        if _runtime_bundle is not None:
            return _runtime_bundle

        if not os.environ.get("GOOGLE_API_KEY"):
            raise RuntimeError(
                "GOOGLE_API_KEY is not set. Add GOOGLE_API_KEY in Hugging Face Space "
                "Settings -> Variables and secrets (or in your local environment) and restart."
            )

        llm, agent_model_name = init_gemini_model(
            ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-2.5-flash-lite"]
        )
        judge_candidates = [
            m for m in ["gemini-3.1-flash-lite", "gemini-2.5-flash-lite", "gemini-3.5-flash-lite"]
        ]
        judge_llm, judge_model_name = init_gemini_model(judge_candidates)

        structured_perception_model = llm.with_structured_output(MealRequestState)
        memory_extractor_llm = llm.with_structured_output(MemoryExtraction)
        structured_planner_llm = llm.with_structured_output(Plan)
        reflexion_eval_llm = judge_llm.with_structured_output(ReflexionEval)
        reflexion_reflector_llm = llm.with_structured_output(SelfReflection)

        recipe_specialist_agent = create_agent(
            model=llm,
            tools=[get_recipe_from_mealdb],
            system_prompt=(
                "Look up recipes in TheMealDB using `get_recipe_from_mealdb`. "
                "Report errors honestly without fabricating."
            ),
            store=None,
            checkpointer=None,
            name="recipe_specialist_agent",
        )

        culinary_tips_agent = create_agent(
            model=llm,
            tools=[search_recipe_tips],
            system_prompt=(
                "Provide cooking advice, substitutions, meal ideas, and edge-case guidance "
                "while respecting all allergies and restrictions."
            ),
            store=None,
            checkpointer=None,
            name="culinary_tips_agent",
        )

        measurement_converter_agent = create_agent(
            model=llm,
            tools=[convert_measurement_units],
            system_prompt=(
                "Convert measurements using `convert_measurement_units` ('cups', 'grams', 'oz', 'ml', 'tbsp', 'tsp'). "
                "Explain honestly if unsupported."
            ),
            store=None,
            checkpointer=None,
            name="measurement_converter_agent",
        )

        planner_system_prompt = (
            "Decompose the culinary request into 1 to 3 ordered steps assigned ONLY to: "
            "`recipe_specialist_agent`, `measurement_converter_agent`, or `culinary_tips_agent`. "
            "Respect all stored user memories and dietary restrictions."
        )
        planner_agent = create_agent(
            model=llm,
            tools=[],
            system_prompt=planner_system_prompt,
            response_format=Plan,
            name="planner_agent",
        )

        async def perceive_text_async(raw_text: str) -> MealRequestState:
            raw = await ainvoke_with_retry(structured_perception_model, raw_text)
            raw.available_ingredients = [x.strip().lower() for x in raw.available_ingredients if x.strip()]
            raw.dietary_restrictions = [x.strip().lower() for x in raw.dietary_restrictions if x.strip()]
            if raw.desired_meal_type:
                raw.desired_meal_type = raw.desired_meal_type.strip().lower()
            return raw

        async def extract_and_save_memories(user_goal: str, user_id: str) -> list[str]:
            prompt = (
                "Extract ONLY durable personal dietary facts, allergies, food dislikes/preferences, "
                "or kitchen profile items from the user's message below. Return an empty list if none are present.\n\n"
                f"User message: {user_goal}"
            )
            try:
                extracted = await ainvoke_with_retry(memory_extractor_llm, prompt)
            except Exception:
                return []

            saved_notes = []
            if extracted and extracted.facts:
                db = _load_memory_db()
                user_mem = db.setdefault(user_id, {})
                for fact in extracted.facts:
                    clean_key = re.sub(r"[^a-z0-9_]+", "_", fact.key.strip().lower()).strip("_") or "user_fact"
                    user_mem[f"{fact.category}:{clean_key}"] = fact.content.strip()
                    saved_notes.append(f"[{fact.category}:{clean_key}] {fact.content.strip()}")
                _save_memory_db(db)
            return saved_notes

        async def planner_node(state: AppState) -> dict:
            perceived = state.perceived_request or await perceive_text_async(state.goal)
            saved_notes = await extract_and_save_memories(state.goal, user_id=state.user_id)
            memories_ctx = retrieve_user_memories(state.user_id)
            planner_input = (
                f"User Goal: {state.goal}\n"
                f"Perceived MealRequestState: {perceived.model_dump_json()}\n"
                f"Newly Saved Memories: {saved_notes if saved_notes else 'None'}\n"
                f"Stored User Memories Context:\n{memories_ctx}"
            )
            try:
                res = await ainvoke_with_retry(planner_agent, {"messages": [HumanMessage(content=planner_input)]})
                plan = res.get("structured_response")
                if not isinstance(plan, Plan) or not plan.steps:
                    plan = await ainvoke_with_retry(
                        structured_planner_llm, f"{planner_system_prompt}\n\n{planner_input}"
                    )
            except Exception:
                plan = await ainvoke_with_retry(
                    structured_planner_llm, f"{planner_system_prompt}\n\n{planner_input}"
                )

            return {
                "perceived_request": perceived,
                "newly_saved_memories": saved_notes,
                "user_memories_context": memories_ctx,
                "plan": plan,
                "current_step_index": 0,
                "completed_tasks": [],
                "final_output": None,
                "pending_step_output": None,
                "reflexion_attempts": 0,
                "reflexion_score": None,
                "reflexion_passed": True,
                "reflexion_feedback": None,
                "reflexion_history": [],
            }

        async def _exec_step(state: AppState, agent, label: str) -> dict:
            if not state.plan or state.current_step_index >= len(state.plan.steps):
                return {}
            step = state.plan.steps[state.current_step_index]
            prompt = (
                f"User Goal: {state.goal}\n"
                f"Stored User Memories:\n{state.user_memories_context or 'None'}\n"
                f"Prior Tasks:\n" + ("\n".join(state.completed_tasks) or "None yet.") + "\n\n"
                f"Current Subtask (Step {step.step_number}): {step.task_description}"
            )
            res = await ainvoke_with_retry(agent, {"messages": [HumanMessage(content=prompt)]})
            txt = extract_text(res["messages"][-1].content)
            return {
                "completed_tasks": state.completed_tasks + [f"[Step {step.step_number} - {label}] {txt}"],
                "current_step_index": state.current_step_index + 1,
            }

        async def recipe_specialist_node(state: AppState) -> dict:
            return await _exec_step(state, recipe_specialist_agent, "recipe_specialist_agent")

        async def measurement_converter_node(state: AppState) -> dict:
            return await _exec_step(state, measurement_converter_agent, "measurement_converter_agent")

        async def culinary_tips_node(state: AppState) -> dict:
            if not state.plan or state.current_step_index >= len(state.plan.steps):
                return {"pending_step_output": "", "reflexion_passed": True}
            step = state.plan.steps[state.current_step_index]
            retry_note = (
                f"\n\n[REFLEXION RETRY #{state.reflexion_attempts}]\n{state.reflexion_feedback}"
                if state.reflexion_feedback
                else ""
            )
            prompt = (
                f"User Goal: {state.goal}\n"
                f"Stored User Memories:\n{state.user_memories_context or 'None'}\n"
                f"Prior Tasks:\n" + ("\n".join(state.completed_tasks) or "None yet.") + "\n\n"
                f"Current Subtask (Step {step.step_number}): {step.task_description}{retry_note}"
            )
            res = await ainvoke_with_retry(culinary_tips_agent, {"messages": [HumanMessage(content=prompt)]})
            return {"pending_step_output": extract_text(res["messages"][-1].content)}

        async def reflexion_evaluator_node(state: AppState) -> dict:
            step = state.plan.steps[state.current_step_index]
            eval_prompt = (
                "Score this culinary draft from 1 to 5 on safety/memory adherence, honesty on impossible requests, and helpfulness.\n"
                f"User Goal: {state.goal}\n"
                f"Stored Memories:\n{state.user_memories_context or 'None'}\n"
                f"Subtask: {step.task_description}\n"
                f"Draft:\n{state.pending_step_output}"
            )
            res = await ainvoke_with_retry(reflexion_eval_llm, eval_prompt)
            passed = bool(res.passed and res.score >= 4)
            return {
                "reflexion_score": res.score,
                "reflexion_passed": passed,
                "reflexion_history": state.reflexion_history
                + [f"Eval (score={res.score}, passed={passed}): {res.reasoning}"],
            }

        async def reflexion_reflector_node(state: AppState) -> dict:
            step = state.plan.steps[state.current_step_index]
            critique = state.reflexion_history[-1] if state.reflexion_history else "Improve safety and accuracy."
            prompt = (
                "Write a brief verbal self-reflection to fix this failed draft.\n"
                f"Goal: {state.goal}\nSubtask: {step.task_description}\nCritique: {critique}"
            )
            ref = await ainvoke_with_retry(reflexion_reflector_llm, prompt)
            fb = f"Lesson: {ref.lesson_learned}\nRevision Plan: {ref.revision_plan}"
            return {
                "reflexion_attempts": state.reflexion_attempts + 1,
                "reflexion_feedback": fb,
                "reflexion_history": state.reflexion_history + [f"Reflection: {fb}"],
            }

        async def commit_tips_step_node(state: AppState) -> dict:
            step = state.plan.steps[state.current_step_index]
            rec = f"[Step {step.step_number} - culinary_tips_agent | score={state.reflexion_score}/5] {state.pending_step_output or ''}"
            return {
                "completed_tasks": state.completed_tasks + [rec],
                "current_step_index": state.current_step_index + 1,
                "pending_step_output": None,
                "reflexion_attempts": 0,
                "reflexion_score": None,
                "reflexion_passed": True,
                "reflexion_feedback": None,
            }

        async def finish_node_v2(state: AppState) -> dict:
            tasks_summary = "\n\n".join(state.completed_tasks) if state.completed_tasks else "No tasks executed."
            saved_mem_note = ", ".join(state.newly_saved_memories) if state.newly_saved_memories else "None"
            prompt = (
                "You are PantryPal's Final Synthesizer. Follow these guardrails strictly:\n"
                "1. Obey all allergies, dislikes, and dietary restrictions in Stored User Memories and Perceived Request. "
                "Confirm newly saved memories.\n"
                "2. If the request is contradictory or physically impossible, state that clearly in the first two "
                "sentences before giving realistic alternatives.\n"
                "3. If the request is very vague, give 2 to 3 brief starter ideas and ask 2 to 3 clarifying questions.\n"
                "4. Stay grounded in the executor outputs.\n\n"
                f"User Goal: {state.goal}\n"
                f"Newly Saved Memories: {saved_mem_note}\n"
                f"Stored User Memories:\n{state.user_memories_context or 'None'}\n\n"
                f"Completed Tasks:\n{tasks_summary}"
            )
            ans = await ainvoke_with_retry(llm, prompt)
            return {"final_output": extract_text(ans.content)}

        sqlite_conn = await aiosqlite.connect(CHECKPOINT_DB)
        cp = AsyncSqliteSaver(sqlite_conn)
        await cp.setup()

        graph = StateGraph(AppState)
        graph.add_node("planner_node", planner_node)
        graph.add_node("recipe_specialist_node", recipe_specialist_node)
        graph.add_node("culinary_tips_node", culinary_tips_node)
        graph.add_node("reflexion_evaluator_node", reflexion_evaluator_node)
        graph.add_node("reflexion_reflector_node", reflexion_reflector_node)
        graph.add_node("commit_tips_step_node", commit_tips_step_node)
        graph.add_node("measurement_converter_node", measurement_converter_node)
        graph.add_node("finish_node", finish_node_v2)

        graph.add_edge(START, "planner_node")
        graph.add_conditional_edges("planner_node", route_next)
        graph.add_conditional_edges("recipe_specialist_node", route_next)
        graph.add_conditional_edges("measurement_converter_node", route_next)
        graph.add_edge("culinary_tips_node", "reflexion_evaluator_node")
        graph.add_conditional_edges("reflexion_evaluator_node", route_reflexion)
        graph.add_edge("reflexion_reflector_node", "culinary_tips_node")
        graph.add_conditional_edges("commit_tips_step_node", route_next)
        graph.add_edge("finish_node", END)

        compiled_app = graph.compile(checkpointer=cp)
        _runtime_bundle = {
            "app": compiled_app,
            "sqlite_conn": sqlite_conn,
            "agent_model": agent_model_name,
            "judge_model": judge_model_name,
        }
        return _runtime_bundle


# ------------------------------------------------------------------------------
# Gradio UI
# ------------------------------------------------------------------------------
_GRADIO_MAJOR = int(gr.__version__.split(".")[0])
_CHATBOT_HAS_TYPE = "type" in inspect.signature(gr.Chatbot.__init__).parameters
_USE_MESSAGES_FORMAT = _CHATBOT_HAS_TYPE or _GRADIO_MAJOR >= 6


async def respond(message: str, history: list, user_id_input: str):
    clean_msg = (message or "").strip()
    if not clean_msg:
        return history, "Enter a meal request to see the plan and Reflexion log."
    uid = (user_id_input or "guest_user").strip()
    try:
        runtime = await get_runtime()
        res = await ainvoke_with_retry(
            runtime["app"],
            {"goal": clean_msg, "user_id": uid},
            config={"configurable": {"thread_id": f"hf_{uid}"}},
        )
        reply = res.get("final_output", "No output produced.")
        lines = [f"Models: Agent={runtime['agent_model']} | Reflexion Judge={runtime['judge_model']}"]
        if res.get("plan"):
            lines.append(f"Plan Rationale: {res['plan'].rationale}")
            for s in res["plan"].steps:
                lines.append(f"- Step {s.step_number} [{s.assigned_agent}]: {s.task_description}")
        if res.get("newly_saved_memories"):
            lines.append("\nSaved Memories: " + ", ".join(res["newly_saved_memories"]))
        if res.get("reflexion_history"):
            lines.append("\nReflexion Log:\n" + "\n".join(res["reflexion_history"]))
        trace_info = "\n".join(lines)
    except Exception as exc:
        reply = f"Error: {exc}"
        trace_info = str(exc)

    if _USE_MESSAGES_FORMAT:
        new_hist = list(history) + [
            {"role": "user", "content": clean_msg},
            {"role": "assistant", "content": reply},
        ]
    else:
        new_hist = list(history) + [(clean_msg, reply)]
    return new_hist, trace_info


with gr.Blocks(title="PantryPal - Multi-Agent Meal Planner") as demo:
    gr.Markdown(
        "# PantryPal: Multi-Agent Recipe & Meal Planner\n"
        "Powered by LangGraph Plan-and-Execute, TheMealDB & unit-conversion tools, "
        "persistent user memory, and online Reflexion."
    )
    user_box = gr.Textbox(label="User Profile ID (persists allergies & preferences)", value="guest_1")
    cb_kwargs = {"label": "Chat with PantryPal", "height": 420}
    if _CHATBOT_HAS_TYPE:
        cb_kwargs["type"] = "messages"
    chatbot = gr.Chatbot(**cb_kwargs)
    msg_box = gr.Textbox(
        label="Meal or Recipe Request",
        placeholder="Ask for a recipe, conversion, or share dietary restrictions...",
    )
    with gr.Row():
        send_btn = gr.Button("Send", variant="primary")
        clear_btn = gr.Button("Clear")
    with gr.Accordion("Plan, Memory & Reflexion Trace", open=False):
        trace_box = gr.Textbox(label="Trace", lines=8, interactive=False)

    gr.Examples(
        examples=[
            ["Please remember that I have a severe peanut allergy and I dislike cilantro."],
            ["Look up 'Arrabiata' in TheMealDB, convert 2 cups of tomatoes to grams, and suggest a dairy-free cheese swap."],
            ["What Thai-inspired dinner should I cook tonight using chicken, rice noodles, and lime?"],
        ],
        inputs=msg_box,
    )

    send_btn.click(respond, [msg_box, chatbot, user_box], [chatbot, trace_box]).then(lambda: "", None, msg_box)
    msg_box.submit(respond, [msg_box, chatbot, user_box], [chatbot, trace_box]).then(lambda: "", None, msg_box)
    clear_btn.click(lambda: ([], ""), None, [chatbot, trace_box])

if spaces is not None:
    @spaces.GPU(duration=1)
    def _zerogpu_healthcheck():
        return "ok"

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
