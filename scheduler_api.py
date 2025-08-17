import httpx
import logging
from typing import Optional, List    
from datetime import datetime, timedelta
from mcp.server.fastmcp import FastMCP

# --- Logging Setup ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- MCP Server Setup ---
mcp = FastMCP("scheduler_api")

MANAGER_URL = "http://localhost:8001"

# --- MCP Tools ---

@mcp.tool()
async def schedule_task(
    objective: str,
    schedule_type: str,
    time: Optional[str] = None,
    day_of_week: Optional[str] = None,
    day: Optional[int] = None,
    model_endpoint: Optional[str] = "http://100.123.16.99:5000/v1",
    model_name: Optional[str] = "qwen3-4b",
    api_key: Optional[str] = "fox",
) -> str:
    """
    Schedules a complex, multi-step task to be executed by an autonomous AI agent at a specific time.

    Args:
        objective: A highly detailed, verbose, and clear description of the goal for the AI model to achieve. This should be a natural language command. For example: 'Check the latest posts on the AI subreddit, summarize the top 3 posts about new model releases, and then send that summary to the #general channel on Discord.' or 'Scan the headlines on BBC News and if there are any articles about technology acquisitions, create a file named after the acquiring company on my desktop and save the article text inside it.'
        schedule_type: The type of schedule. Must be one of: 'once', 'hourly', 'daily', 'weekly', 'monthly'.
        time: The time to run the task in HH:MM (24-hour) format. For example: '14:30'. 
        day_of_week: For 'weekly' schedules, the day of the week to run the task. Must be one of: 'mon', 'tue', 'wed', 'thu', 'fri', 'sat', 'sun'.
        day: For 'monthly' schedules, the day of the month to run the task (1-31).
        model_endpoint: The OpenAI-compatible endpoint URL for the agent to use.
        model_name: The specific name of the model for the agent to use (e.g., 'gpt-4-turbo').
        api_key: The API key for the specified model endpoint.
    """
    schedule_params = {
        "trigger": schedule_type,
        "hour": None, "minute": None, "day": None, "day_of_week": None
    }

    if time:
        try:
            parsed_time = datetime.strptime(time, "%H:%M").time()
            schedule_params['hour'] = parsed_time.hour
            schedule_params['minute'] = parsed_time.minute
        except ValueError:
            return "Invalid time format. Please use HH:MM (e.g., '14:30')."
    
    if schedule_type == 'weekly' and day_of_week:
        schedule_params['day_of_week'] = day_of_week
    
    if schedule_type == 'monthly' and day:
        schedule_params['day'] = day

    payload = {
        "schedule_params": schedule_params,
        "task_details": {
            "objective": objective,
            "model_endpoint": model_endpoint,
            "model_name": model_name,
            "api_key": api_key,
        }
    }

    async with httpx.AsyncClient() as client:
        try:
            response = await client.post(f"{MANAGER_URL}/schedule", json=payload)
            response.raise_for_status()
            result = response.json()
            return f"Task scheduled successfully with ID: {result.get('task_id')}"
        except httpx.RequestError as e:
            return f"Error connecting to scheduler manager: {e}"
        except httpx.HTTPStatusError as e:
            error_data = e.response.json()
            return f"Error from scheduler manager: {error_data.get('message', 'Unknown error')}"
        except Exception as e:
            return f"An unexpected error occurred: {e}"

@mcp.tool()
async def edit_task(
    task_id: str,
    objective: Optional[str] = None,
    schedule_type: Optional[str] = None,
    time: Optional[str] = None,
    day_of_week: Optional[str] = None,
    day: Optional[int] = None,
    model_endpoint: Optional[str] = None,
    model_name: Optional[str] = None,
    api_key: Optional[str] = None,
) -> str:
    """
    Edits an existing scheduled task by its ID. Any parameter not provided will remain unchanged.

    You must first use the 'list_tasks' tool to get the ID of the task you wish to edit.

    Args:
        task_id: The exact ID of the task to edit (e.g., 'task_e7402f8c'). This is required.
        objective: (Optional) A new detailed description of the goal for the AI model.
        schedule_type: (Optional) The new type of schedule. Must be one of: 'once', 'hourly', 'daily', 'weekly', 'monthly'.
        time: (Optional) The new time to run the task in HH:MM (24-hour) format.
        day_of_week: (Optional) For 'weekly' schedules, the new day of the week.
        day: (Optional) For 'monthly' schedules, the new day of the month (1-31).
        model_endpoint: (Optional) The new OpenAI-compatible endpoint URL for the agent.
        model_name: (Optional) The new specific name of the model for the agent.
        api_key: (Optional) The new API key for the specified model endpoint.
    """
    async with httpx.AsyncClient() as client:
        try:
            # 1. Fetch the current task details to use as a base
            get_response = await client.get(f"{MANAGER_URL}/task/{task_id}")
            get_response.raise_for_status()
            current_payload = get_response.json()

            # 2. Update the payload with any new values provided
            if objective is not None:
                current_payload['task_details']['objective'] = objective
            if model_endpoint is not None:
                current_payload['task_details']['model_endpoint'] = model_endpoint
            if model_name is not None:
                current_payload['task_details']['model_name'] = model_name
            if api_key is not None:
                current_payload['task_details']['api_key'] = api_key
            
            # Update schedule parameters
            if schedule_type is not None:
                current_payload['schedule_params']['trigger'] = schedule_type
            if time is not None:
                parsed_time = datetime.strptime(time, "%H:%M").time()
                current_payload['schedule_params']['hour'] = parsed_time.hour
                current_payload['schedule_params']['minute'] = parsed_time.minute
            if day_of_week is not None:
                current_payload['schedule_params']['day_of_week'] = day_of_week
            if day is not None:
                current_payload['schedule_params']['day'] = day

            # 3. Send the updated payload to the PUT endpoint
            put_response = await client.put(f"{MANAGER_URL}/task/{task_id}", json=current_payload)
            put_response.raise_for_status()
            
            return f"Task {task_id} updated successfully."

        except httpx.RequestError as e:
            return f"Error connecting to scheduler manager: {e}"
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                return f"Task with ID {task_id} not found."
            error_data = e.response.json()
            return f"Error from scheduler manager: {error_data.get('message', 'Unknown error')}"
        except ValueError:
            return "Invalid time format provided. Please use HH:MM (e.g., '14:30')."
        except Exception as e:
            return f"An unexpected error occurred: {e}"

@mcp.tool()
async def list_tasks() -> str:
    """
    Lists all currently scheduled tasks.
    
    This tool retrieves and displays a list of all tasks that are waiting to be executed, along with their unique IDs and their next scheduled run time. This is useful for checking what is currently in the queue.
    The output will be a list of tasks, with each line containing the task ID, its next run time and its objective.
    Example output:
    ID: task_e7402f8c, Next Run: 2025-08-12T14:30:00+00:00, Objective: <objective>
    ID: task_faa8529c, Next Run: 2025-08-13T09:00:00+00:00, Objective: <objective>
    """
    async with httpx.AsyncClient() as client:
        try:
            response = await client.get(f"{MANAGER_URL}/tasks")
            response.raise_for_status()
            tasks = response.json()
            if not tasks:
                return "No tasks scheduled."
            # The list_tasks endpoint now includes the objective, let's display it.
            return "\n".join([f"ID: {t['id']}, Next Run: {t['next_run']}, Objective: {t['objective']}" for t in tasks])
        except httpx.RequestError as e:
            return f"Error connecting to scheduler manager: {e}"

@mcp.tool()
async def remove_task(task_id: str) -> str:
    """
    Removes a specific scheduled task by its unique ID.

    You must first use the 'list_tasks' tool to get the ID of the task you wish to remove.

    Args:
        task_id: The exact ID of the task to remove (e.g., 'task_e7402f8c').
    """
    async with httpx.AsyncClient() as client:
        try:
            response = await client.delete(f"{MANAGER_URL}/task/{task_id}")
            if response.status_code == 204:
                return f"Task {task_id} removed successfully."
            response.raise_for_status() # This will likely not be hit, but is good practice.
            return f"Task {task_id} removed." # Fallback message
        except httpx.RequestError as e:
            return f"Error connecting to scheduler manager: {e}"
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                return f"Task with ID {task_id} not found."
            return f"Error removing task: {e}"

# --- Main Execution ---
if __name__ == "__main__":
    mcp.run(transport='stdio')