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
from typing import Optional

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
    The core function that gets executed by the scheduler, with support for multi-step tool chaining.
    A 'max_tool_calls' limit is in place to prevent infinite loops.
    Now prevents duplicate tool calls with the same arguments and tool name.
    """
    global mcp_manager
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

    try:
        local_client = OpenAI(base_url=task_details["model_endpoint"], api_key=task_details["api_key"])
        
        discovered_tools = await mcp_manager.discover_all_tools()
        all_tools = [tool for server_tools in discovered_tools.values() if isinstance(server_tools, list) for tool in server_tools]
        formatted_tools = [format_mcp_tool_for_model(tool) for tool in all_tools if tool]
        
        if not formatted_tools:
            logging.warning(f"Task {task_id}: No tools were discovered. The agent will proceed without tool capabilities.")

        current_time = datetime.now().strftime("%d/%b/%Y %H:%M")
        messages = [
            {"role": "system", "content": f"""You are an autonomous agent. Your goal is to complete the user's objective. Use the available tools step-by-step to gather information and execute actions. Only provide a final answer when the objective is fully met or if you determine it is impossible to complete. Do not ask for any kind of confirmation.

There is no need to converse with the user, as you do not interact with the user. At the end of the task either, "Task completed successfully." or "Task failed: <reason>"
If the user says to send them something, always use ntfy unless specified otherwise.

You have access to a set of tools to help you complete the objective. You can use only one tool per message, and you’ll receive the result of that tool in the next response. To complete a task, use tools step by step—each step should be guided by the outcome of the previous one.
Tool Usage Rules:
1. Always provide the correct values as arguments when using tools. Do not pass variable names—use actual values instead.
2. You may perform multiple tool steps to complete a task.
3. Avoid repeating a tool call with exactly the same parameters to prevent infinite loops.
             
User details:
- Username: {getpass.getuser()} 
- OS: {platform.system()}
- Current date time: {current_time}"""},
            {"role": "user", "content": task_details["objective"]},
        ]

        for i in range(max_tool_calls):
            logging.info(f"Task {task_id}: Starting reasoning cycle {i + 1}/{max_tool_calls}.")
            
            response = local_client.chat.completions.create(
                model=task_details["model_name"],
                messages=messages,
                tools=formatted_tools if formatted_tools else None,
                tool_choice="auto" if formatted_tools else None,
                temperature=0.6,
                top_p=0.95,
                extra_body={
                    "top_k": 20,
                    "min_p": 0.00,
                    "presence_penalty": 1.0,
                }
            )

            response_message = response.choices[0].message

            if response_message.tool_calls:
                logging.info(f"Task {task_id}: Model requested {len(response_message.tool_calls)} tool(s).")
                messages.append(response_message)
                
                # Track duplicates only within this message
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

                # Remove <think> tags.
                final_content = re.sub(r"<think>(.*?)</think>", "", final_content, flags=re.DOTALL).strip()

                # POST result to https://ntfy.f0x.gay using requests.
                requests.post("https://ntfy.f0x.gay/ai_task_results",
                                data=final_content,
                                headers={
                                    "Title": f"Task completed: {task_id}" if "completed" in final_content else "Task failed",
                                    "Tags": "white_check_mark" if "completed" in final_content else "triangular_flag_on_post",
                                })

                logging.info(f"Task {task_id} completed successfully. Final result: {final_content}")
                return

        logging.warning(f"Task {task_id} stopped after reaching the maximum of {max_tool_calls} tool call cycles.")

    except Exception as e:
        logging.error(f"A critical error occurred during the execution of task {task_id}: {e}", exc_info=True)
    
def _prepare_job_params(task_id: str, payload: dict) -> dict:
    """
    Helper function to create the parameter dict for scheduler.add_job.
    This function now correctly handles the difference between DateTrigger and CronTrigger.
    """
    incoming_params = payload['schedule_params']
    
    # The frontend now sends the schedule_type ('once', 'daily', etc.) as the trigger
    schedule_type = incoming_params.get('trigger')

    # This is the dictionary we will build and return
    job_params = {
        'id': task_id,
        'func': execute_scheduled_task,
        'args': [task_id],
        'replace_existing': True,
    }

    if schedule_type == 'once':
        job_params['trigger'] = 'date'
        now = datetime.now()
        run_date = now  # Default to "run now"

        # If a specific time was provided, calculate the future datetime
        if incoming_params.get('hour') is not None and incoming_params.get('minute') is not None:
            hour = incoming_params['hour']
            minute = incoming_params['minute']
            
            # Create the datetime object for today at the specified time
            run_date = now.replace(hour=hour, minute=minute, second=0, microsecond=0)

            # If that time has already passed for today, schedule it for tomorrow
            if run_date < now:
                run_date += timedelta(days=1)
        
        job_params['run_date'] = run_date

    else: # This handles 'hourly', 'daily', 'weekly', 'monthly'
        job_params['trigger'] = 'cron'
        # Copy only the valid cron arguments from the incoming payload
        for key in ['minute', 'hour', 'day', 'day_of_week']:
            if key in incoming_params and incoming_params[key] is not None:
                # Special case for hourly: frontend sends hour/minute, but we only need minute.
                if schedule_type == 'hourly' and key == 'hour':
                    continue
                job_params[key] = incoming_params[key]
        
        # For hourly tasks, if no minute is specified, default to the start of the hour
        if schedule_type == 'hourly' and 'minute' not in job_params:
            job_params['minute'] = 0

    return job_params

# --- API Endpoints ---
async def schedule_task_endpoint(request: Request) -> JSONResponse:
    payload = await request.json()
    task_id = f"task_{uuid.uuid4().hex[:8]}"
    
    try:
        job_params = _prepare_job_params(task_id, payload)
        job = scheduler.add_job(**job_params)
        scheduled_task_details[task_id] = payload # Store the full payload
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
        # First, remove the old job from the scheduler
        scheduler.remove_job(task_id)
    except JobLookupError:
        logging.warning(f"Job {task_id} not found in scheduler during update, but proceeding to add new job.")
        pass # Job might have already run (if 'once') but we still want to re-schedule it.
    
    try:
        # Now, add the new job with the same ID
        job_params = _prepare_job_params(task_id, payload)
        job = scheduler.add_job(**job_params)
        scheduled_task_details[task_id] = payload # Update the stored details
        logging.info(f"Updated task {task_id}. Next run: {job.next_run_time}")
        return JSONResponse({"status": "success", "task_id": task_id})
    except ValueError as e:
        return JSONResponse({"status": "error", "message": str(e)}, status_code=400)
    except Exception as e:
        logging.error(f"Error updating task {task_id}: {e}")
        return JSONResponse({"status": "error", "message": str(e)}, status_code=500)

async def list_tasks_endpoint(request: Request) -> JSONResponse:
    if not scheduler.get_jobs():
        return JSONResponse([])
    tasks_list = []
    for job in scheduler.get_jobs():
        task_details = scheduled_task_details.get(job.id, {}).get("task_details", {})
        tasks_list.append({
            "id": job.id, 
            "next_run": job.next_run_time.isoformat() if job.next_run_time else None,
            "objective": task_details.get("objective", "N/A") # Include objective
        })
    return JSONResponse(tasks_list)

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
        # If the job isn't in the scheduler but is in our details list, still remove it
        if task_id in scheduled_task_details:
             del scheduled_task_details[task_id]
             logging.info(f"Removed orphaned task details for {task_id}")
             return Response(status_code=204)
        return JSONResponse({"status": "error", "message": "Task not found"}, status_code=404)
    except Exception as e:
        logging.error(f"Error removing task {task_id}: {e}")
        return JSONResponse({"status": "error", "message": str(e)}, status_code=500)

# --- App Lifespan ---
@asynccontextmanager
async def lifespan(app: Starlette):
    global mcp_manager
    logging.info("Starting scheduler manager...")
    scheduler.start()
    try:
        with open("mcp_servers.json", "r") as f:
            config = json.load(f)
            mcp_manager = MCPManager(config.get("mcpServers", {}))
    except FileNotFoundError:
        logging.warning("mcp_servers.json not found. External tools will be unavailable.")
        mcp_manager = MCPManager({})
    except Exception as e:
        logging.error(f"Failed to initialize MCP Manager: {e}")
        mcp_manager = MCPManager({})
    
    yield
    
    logging.info("Shutting down scheduler manager...")
    scheduler.shutdown()

# --- Starlette App ---
app = Starlette(
    lifespan=lifespan,
    routes=[
        Route("/schedule", schedule_task_endpoint, methods=["POST"]),
        Route("/tasks", list_tasks_endpoint, methods=["GET"]),
        Route("/task/{task_id}", get_task_details_endpoint, methods=["GET"]),
        Route("/task/{task_id}", update_task_endpoint, methods=["PUT"]),
        Route("/task/{task_id}", remove_task_endpoint, methods=["DELETE"]),
    ],
    middleware=middleware,
)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001)