import asyncio
import getpass
import platform
import uuid
import re
import requests
import json
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from typing import Optional, List, Dict

import uvicorn
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.jobstores.base import JobLookupError
from mcp_integration import MCPManager
from openai import OpenAI
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.routing import Route
from starlette.responses import JSONResponse, Response

# --- Logging Setup ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

middleware = [
    Middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
]

# --- Global Objects ---
scheduler = AsyncIOScheduler()
mcp_manager: Optional[MCPManager] = None
# This will now store the full payload for editing purposes
# Key: task_id, Value: full payload received from /schedule
scheduled_task_details = {}
# New globals for running tasks and reminders
running_tasks = set()
REMINDERS_FILE = "reminders.txt"

discovered_formatted_tools: List[Dict] = []

# --- Reminders Helper Functions ---
def get_reminders_content() -> str:
    """Reads reminders from the persistent file."""
    try:
        with open(REMINDERS_FILE, "r") as f:
            return f.read()
    except FileNotFoundError:
        return ""

def save_reminders_content(content: str):
    """Saves reminders to the persistent file."""
    with open(REMINDERS_FILE, "w") as f:
        f.write(content)

def format_mcp_tool_for_model(mcp_tool) -> dict:
    """Converts an MCP Tool to the OpenAI format."""
    try:
        return {
            "type": "function",
            "function": {
                "name": mcp_tool.name,
                "description": mcp_tool.description,
                "parameters": mcp_tool.inputSchema
            }
        }
    except AttributeError as e:
        logging.error(f"Error formatting tool: {e}")
        return {}

async def execute_scheduled_task(task_id: str, max_tool_calls: int = 10):
    """
    The core function that gets executed by the scheduler. It now tracks its running state,
    handles the %reminders% placeholder, and uses only the tools enabled for the task.
    """
    global mcp_manager, running_tasks, discovered_formatted_tools
    
    if task_id in running_tasks:
        logging.warning(f"Task {task_id} is already running. Skipping this scheduled execution to prevent overlap.")
        return

    logging.info(f"Executing task: {task_id}")
    task_info = scheduled_task_details.get(task_id)

    if not task_info:
        logging.warning(f"Task {task_id} not found in scheduled_task_details dictionary.")
        return

    task_details = task_info.get("task_details", {})
    if not task_details:
        logging.warning(f"Task details missing for task {task_id}")
        return

    if not mcp_manager:
        logging.error("MCP Manager not initialized. Cannot execute task.")
        return

    running_tasks.add(task_id)
    try:
        local_client = OpenAI(base_url=task_details["model_endpoint"], api_key=task_details["api_key"])
        
        # --- CHANGE START: Select tools for this specific task ---
        enabled_tool_names = task_details.get("enabled_tools")

        # If a list of tool names is provided and is not empty, filter the global list.
        # Otherwise, default to all discovered tools.
        if enabled_tool_names:
            tools_for_this_run = [
                tool for tool in discovered_formatted_tools 
                if tool.get('function', {}).get('name') in enabled_tool_names
            ]
            logging.info(f"Task {task_id}: Executing with {len(tools_for_this_run)} specific tools.")
        else:
            tools_for_this_run = discovered_formatted_tools
            logging.info(f"Task {task_id}: Executing with all {len(tools_for_this_run)} available tools (default).")

        if not tools_for_this_run:
            logging.warning(f"Task {task_id}: No tools were available for this run. The agent will proceed without tool capabilities.")
        # --- CHANGE END ---

        current_time = datetime.now().strftime("%A %d/%b/%Y %H:%M")
        
        objective = task_details["objective"]
        if "%reminders%" in objective:
            reminders_text = get_reminders_content()
            if reminders_text:
                formatted_reminders = f"\n\n--- IMPORTANT REMINDERS ---\n{reminders_text}\n---------------------------\n"
                objective = objective.replace("%reminders%", formatted_reminders)
            else:
                objective = objective.replace("%reminders%", "")

        messages = [
            {"role": "system", "content": f"""You are an autonomous agent. Your goal is to complete the user's objective. Use the available tools step-by-step to gather information and execute actions. Only provide a final answer when the objective is fully met or if you determine it is impossible to complete. Do not ask for any kind of confirmation.

There is no need to converse with the user, as you do not interact with the user. At the end of the task either, "Task completed successfully." or "Task failed: <reason>"
When the user says to send them anything, ALWAYS send using notification unless specified otherwise.
Do not assume anything about the user's knowledge or intentions. Always search for relevant information and context before making decisions.

You have access to a set of tools to help you complete the objective. You can use only one tool per message, and you’ll receive the result of that tool in the next response. To complete a task, use tools step by step—each step should be guided by the outcome of the previous one.
Tool Usage Rules:
1. Always provide the correct values as arguments when using tools. Do not pass variable names—use actual values instead.
2. You may perform multiple tool steps to complete a task.
3. Avoid repeating a tool call with exactly the same parameters to prevent infinite loops.
             
User details:
- Username: {getpass.getuser()} 
- OS: {platform.system()}
- Current date time: {current_time}"""},
            {"role": "user", "content": objective},
        ]

        for i in range(max_tool_calls):
            logging.info(f"Task {task_id}: Starting reasoning cycle {i + 1}/{max_tool_calls}.")
            
            response = local_client.chat.completions.create(
                model=task_details["model_name"],
                messages=messages,
                tools=tools_for_this_run if tools_for_this_run else None,
                tool_choice="auto" if tools_for_this_run else None,
            )

            response_message = response.choices[0].message

            if response_message.tool_calls:
                logging.info(f"Task {task_id}: Model requested {len(response_message.tool_calls)} tool(s).")

                tool_calls_list = [
                    {"id": tc.id, "type": tc.type, "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                    for tc in response_message.tool_calls
                ]

                messages.append({
                    "role": "assistant",
                    "content": response_message.content,
                    "tool_calls": tool_calls_list,
                })
                tool_calls_seen = set()
                for tool_call in response_message.tool_calls:
                    function_name = tool_call.function.name
                    try:
                        function_args = json.loads(tool_call.function.arguments)
                        args_json = json.dumps(function_args, sort_keys=True)
                        tool_call_signature = (function_name, args_json)
                        if tool_call_signature in tool_calls_seen:
                            logging.info(f"Duplicate tool call in same message for '{function_name}' with args {function_args}. Skipping.")
                            continue
                        tool_calls_seen.add(tool_call_signature)
                        logging.info(f"Agent calling tool: '{function_name}' with args: {function_args}")
                        
                        result = await mcp_manager.call_tool(function_name, function_args)
                        logging.info(f"Tool '{function_name}' executed successfully with result: {result}")
                        
                        messages.append({"tool_call_id": tool_call.id, "role": "tool", "name": function_name, "content": str(result)})
                        logging.info(f"Tool '{function_name}' executed successfully.")
                        
                    except json.JSONDecodeError as e:
                        error_msg = f"Error: Invalid JSON arguments provided for {function_name}. Details: {e}"
                        logging.error(error_msg)
                        messages.append({"tool_call_id": tool_call.id, "role": "tool", "name": function_name, "content": error_msg})
                    except Exception as e:
                        error_msg = f"Error executing tool '{function_name}': {e}"
                        logging.error(error_msg)
                        messages.append({"tool_call_id": tool_call.id, "role": "tool", "name": function_name, "content": error_msg})
                
                continue
            else:
                final_content = response_message.content
                final_content = re.sub(r"<think>(.*?)</think>", "", final_content, flags=re.DOTALL).strip()
                requests.post("https://ntfy.f0x.gay/ai_task_results",
                                data=final_content,
                                headers={
                                    "Title": f"Task completed: {task_id}" if "completed" in final_content else "Task failed",
                                    "Tags": "white_check_mark" if "completed" in final_content else "triangular_flag_on_post",
                                })
                logging.info(messages)
                logging.info(f"Task {task_id} completed successfully. Final result: {final_content}")
                return

        logging.warning(f"Task {task_id} stopped after reaching the maximum of {max_tool_calls} tool call cycles.")

    except Exception as e:
        logging.error(f"A critical error occurred during the execution of task {task_id}: {e}", exc_info=True)
    finally:
        running_tasks.discard(task_id)
        logging.info(f"Task {task_id} finished. Removed from running tasks set.")
    
def _prepare_job_params(task_id: str, payload: dict) -> dict:
    """Helper function to create the parameter dict for scheduler.add_job."""
    incoming_params = payload['schedule_params']
    schedule_type = incoming_params.get('trigger')

    job_params = {
        'id': task_id,
        'func': execute_scheduled_task,
        'args': [task_id],
        'replace_existing': True,
    }

    if schedule_type == 'once':
        job_params['trigger'] = 'date'
        now = datetime.now()
        run_date = now

        if incoming_params.get('hour') is not None and incoming_params.get('minute') is not None:
            hour, minute = incoming_params['hour'], incoming_params['minute']
            run_date = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
            if run_date < now:
                run_date += timedelta(days=1)
        
        job_params['run_date'] = run_date
    else:
        job_params['trigger'] = 'cron'
        for key in ['minute', 'hour', 'day', 'day_of_week']:
            if key in incoming_params and incoming_params[key] is not None:
                if schedule_type == 'hourly' and key == 'hour':
                    continue
                job_params[key] = incoming_params[key]
        if schedule_type == 'hourly' and 'minute' not in job_params:
            job_params['minute'] = 0

    return job_params

# --- API Endpoints ---
async def schedule_task_endpoint(request: Request) -> JSONResponse:
    payload = await request.json()
    task_id = f"task_{uuid.uuid4().hex[:8]}"
    
    try:
        # We store the full payload, which now includes 'enabled_tools'
        job_params = _prepare_job_params(task_id, payload)
        job = scheduler.add_job(**job_params)
        scheduled_task_details[task_id] = payload
        logging.info(f"Scheduled task {task_id}. Next run: {job.next_run_time}")
        return JSONResponse({"status": "success", "task_id": task_id})
    except ValueError as e:
        return JSONResponse({"status": "error", "message": str(e)}, status_code=400)
    except Exception as e:
        logging.error(f"Error scheduling task: {e}")
        return JSONResponse({"status": "error", "message": str(e)}, status_code=500)

async def update_task_endpoint(request: Request) -> Response:
    task_id = request.path_params['task_id']
    if task_id not in scheduled_task_details:
        return JSONResponse({"status": "error", "message": "Task not found"}, status_code=404)
        
    payload = await request.json()

    try:
        scheduler.remove_job(task_id)
    except JobLookupError:
        logging.warning(f"Job {task_id} not found in scheduler during update, proceeding to add new job.")
        pass
    
    try:
        job_params = _prepare_job_params(task_id, payload)
        job = scheduler.add_job(**job_params)
        # The new payload, with potentially different enabled_tools, is saved.
        scheduled_task_details[task_id] = payload
        logging.info(f"Updated task {task_id}. Next run: {job.next_run_time}")
        return JSONResponse({"status": "success", "task_id": task_id})
    except ValueError as e:
        return JSONResponse({"status": "error", "message": str(e)}, status_code=400)
    except Exception as e:
        logging.error(f"Error updating task {task_id}: {e}")
        return JSONResponse({"status": "error", "message": str(e)}, status_code=500)

async def list_tasks_endpoint(request: Request) -> JSONResponse:
    tasks_list = []
    for job in scheduler.get_jobs():
        task_info = scheduled_task_details.get(job.id, {})
        task_details = task_info.get("task_details", {})
        tasks_list.append({
            "id": job.id, 
            "next_run": job.next_run_time.isoformat() if job.next_run_time else None,
            "objective": task_details.get("objective", "N/A"),
            # Include enabled_tools so frontend can be aware of it if needed
            "enabled_tools": task_details.get("enabled_tools") 
        })
    return JSONResponse(sorted(tasks_list, key=lambda x: x['next_run'] or ''))

async def get_task_details_endpoint(request: Request) -> JSONResponse:
    task_id = request.path_params['task_id']
    details = scheduled_task_details.get(task_id)
    if not details:
        return JSONResponse({"status": "error", "message": "Task not found"}, status_code=404)
    return JSONResponse(details)

async def remove_task_endpoint(request: Request) -> Response:
    task_id = request.path_params['task_id']
    try:
        scheduler.remove_job(task_id)
        if task_id in scheduled_task_details:
            del scheduled_task_details[task_id]
        logging.info(f"Removed task {task_id}")
        return Response(status_code=204)
    except JobLookupError:
        if task_id in scheduled_task_details:
             del scheduled_task_details[task_id]
             logging.info(f"Removed orphaned task details for {task_id}")
             return Response(status_code=204)
        return JSONResponse({"status": "error", "message": "Task not found"}, status_code=404)

async def list_running_tasks_endpoint(request: Request) -> JSONResponse:
    tasks_list = []
    for task_id in running_tasks:
        task_details = scheduled_task_details.get(task_id, {}).get("task_details", {})
        tasks_list.append({
            "id": task_id,
            "objective": task_details.get("objective", "N/A")
        })
    return JSONResponse(tasks_list)

async def get_reminders_endpoint(request: Request) -> JSONResponse:
    return JSONResponse({"content": get_reminders_content()})

async def save_reminders_endpoint(request: Request) -> Response:
    payload = await request.json()
    content = payload.get("content", "")
    save_reminders_content(content)
    logging.info("Reminders have been updated.")
    return Response(status_code=204)

# --- CHANGE START: New endpoint to provide tools to the frontend ---
async def list_available_tools_endpoint(request: Request) -> JSONResponse:
    """New endpoint to list all discovered tools for the frontend UI."""
    return JSONResponse(discovered_formatted_tools)
# --- CHANGE END ---


@asynccontextmanager
async def lifespan(app: Starlette):
    global mcp_manager, discovered_formatted_tools
    logging.info("Starting scheduler manager...")
    
    if not get_reminders_content():
        save_reminders_content("")

    try:
        with open("mcp_servers.json", "r") as f:
            server_configs = json.load(f).get("mcpServers", {})
    except (FileNotFoundError, json.JSONDecodeError) as e:
        logging.warning(f"Could not load mcp_servers.json: {e}. External tools will be unavailable.")
        server_configs = {}
    
    async with MCPManager(server_configs) as manager:
        mcp_manager = manager

        logging.info("Performing one-time tool discovery at startup...")
        all_tool_defs = manager.get_all_tool_definitions()
        discovered_formatted_tools = [format_mcp_tool_for_model(tool) for tool in all_tool_defs if tool]
        logging.info(f"Startup complete. Discovered and cached {len(discovered_formatted_tools)} tools.")
        
        scheduler.start()
        
        yield
        
        logging.info("Shutting down scheduler manager...")
        scheduler.shutdown()

# --- Starlette App ---
app = Starlette(
    lifespan=lifespan,
    routes=[
        Route("/schedule", schedule_task_endpoint, methods=["POST"]),
        Route("/tasks", list_tasks_endpoint, methods=["GET"]),
        Route("/tasks/running", list_running_tasks_endpoint, methods=["GET"]),
        Route("/task/{task_id}", get_task_details_endpoint, methods=["GET"]),
        Route("/task/{task_id}", update_task_endpoint, methods=["PUT"]),
        Route("/task/{task_id}", remove_task_endpoint, methods=["DELETE"]),
        Route("/reminders", get_reminders_endpoint, methods=["GET"]),
        Route("/reminders", save_reminders_endpoint, methods=["POST"]),
        # --- CHANGE START: Add the new /tools route ---
        Route("/tools", list_available_tools_endpoint, methods=["GET"]),
        # --- CHANGE END ---
    ],
    middleware=middleware,
)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001)