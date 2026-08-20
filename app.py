import os
import json
import difflib
from typing import Any

import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI

app = FastAPI(title="Music Recommendation Agent")

# Public GitHub dataset used by the tools.
DATASET_URL = (
    "https://raw.githubusercontent.com/Thirumurugan240/"
    "Story_Music_Recommendation/main/data/songs.json"
)

SYSTEM_PROMPT = """
You are a specialized Music Recommendation Agent.

Your job is to help users discover songs based on the type, mood, or feeling
of music they request.

You have two tools:
1. music_tool: finds songs from the GitHub music dataset using a requested
   music type/mood.
2. artist_tool: finds the artist/singer for a particular song from the same
   GitHub dataset.

Rules:
- Always use the available tools to obtain song and artist information.
- Never invent, guess, or hallucinate song names or artist names.
- Only recommend songs returned by music_tool.
- If the user specifies a music type or mood, pass that requirement to
  music_tool.
- If the user asks for the artist of a particular song, use artist_tool.
- If the user asks for songs and artists, use the appropriate tools.
- If the requested music type is not available in the dataset, clearly say
  that no matching songs were found.
- If a song exists but its artist cannot be found, say the artist information
  is unavailable.
- Keep responses simple, friendly, and concise.
- Present recommendations clearly using song name and artist name.
- The user's message is runtime input. Never assume a predefined user input.

For questions unrelated to music recommendation, songs, music types, or
artists, respond exactly:
"I am a Music Recommendation Agent. I can help you find songs and artists based on your preferred type or mood of music."
"""


def load_dataset() -> list[dict[str, Any]]:
    """Load the current song data from the GitHub JSON dataset."""
    response = requests.get(DATASET_URL, timeout=15)
    response.raise_for_status()
    data = response.json()

    if not isinstance(data, list):
        raise ValueError("GitHub dataset is not a JSON list.")

    return [row for row in data if isinstance(row, dict)]


@tool
def music_tool(music_type: str) -> str:
    """Find songs in the GitHub dataset matching a requested music type or mood."""
    try:
        songs = load_dataset()
    except Exception as exc:
        return f"Music dataset could not be loaded: {exc}"

    requested = music_type.strip().lower()
    if not requested:
        return "No music type or mood was provided."

    matches = []
    for song in songs:
        mood = str(song.get("mood", "")).strip().lower()
        title = str(song.get("title", "")).strip()
        artist = str(song.get("artist", "")).strip()

        if requested == mood or requested in mood or mood in requested:
            matches.append({
                "title": title,
                "artist": artist,
                "mood": song.get("mood", "")
            })

    # Also allow a close spelling match against the moods actually present.
    if not matches:
        moods = sorted({
            str(song.get("mood", "")).strip().lower()
            for song in songs
            if song.get("mood")
        })
        close = difflib.get_close_matches(requested, moods, n=1, cutoff=0.75)
        if close:
            for song in songs:
                if str(song.get("mood", "")).strip().lower() == close[0]:
                    matches.append({
                        "title": str(song.get("title", "")),
                        "artist": str(song.get("artist", "")),
                        "mood": song.get("mood", "")
                    })

    if not matches:
        return (
            f"No matching songs were found for '{music_type}' in the dataset. "
            f"Available dataset moods/types include: "
            f"{', '.join(sorted(set(str(s.get('mood')) for s in songs if s.get('mood'))))}."
        )

    # Keep tool output compact.
    return json.dumps(matches[:10], ensure_ascii=False)


@tool
def artist_tool(song_name: str) -> str:
    """Find the artist/singer for a song in the GitHub dataset."""
    try:
        songs = load_dataset()
    except Exception as exc:
        return f"Music dataset could not be loaded: {exc}"

    requested = song_name.strip().lower()

    for song in songs:
        title = str(song.get("title", "")).strip()
        if title.lower() == requested:
            artist = str(song.get("artist", "")).strip()
            if artist:
                return json.dumps({
                    "title": title,
                    "artist": artist
                }, ensure_ascii=False)
            return f"The artist information for '{song_name}' is unavailable."

    # Give the model enough information to explain that the song was not found,
    # without guessing an artist.
    titles = [str(s.get("title", "")) for s in songs if s.get("title")]
    close = difflib.get_close_matches(song_name, titles, n=3, cutoff=0.75)

    if close:
        return (
            f"'{song_name}' was not found as an exact song title in the dataset. "
            f"Possible dataset titles are: {', '.join(close)}. Do not guess the artist."
        )

    return f"The song '{song_name}' was not found in the GitHub dataset."


TOOLS = [music_tool, artist_tool]
TOOL_MAP = {tool_.name: tool_ for tool_ in TOOLS}

# GOOGLE_API_KEY is read automatically by langchain-google-genai.
if not os.getenv("GOOGLE_API_KEY"):
    raise RuntimeError("GOOGLE_API_KEY environment variable is not set.")

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0,
    max_retries=2,
)

llm_with_tools = llm.bind_tools(TOOLS)


def run_agent(user_input: str) -> str:
    """Run one complete runtime conversation turn with tool calling."""
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=user_input),
    ]

    # Allow a few tool-call rounds so the model can obtain artists after
    # retrieving songs.
    for _ in range(5):
        response = llm_with_tools.invoke(messages)
        messages.append(response)

        tool_calls = getattr(response, "tool_calls", None)
        if not tool_calls:
            return response.text if hasattr(response, "text") else str(response.content)

        for call in tool_calls:
            tool_name = call["name"]
            selected_tool = TOOL_MAP.get(tool_name)

            if selected_tool is None:
                result = f"Unknown tool requested: {tool_name}"
            else:
                try:
                    result = selected_tool.invoke(call["args"])
                except Exception as exc:
                    result = f"Tool execution failed: {exc}"

            messages.append(
                ToolMessage(
                    content=str(result),
                    tool_call_id=call["id"],
                )
            )

    return "I couldn't complete the music search. Please try again."


class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    response: str


@app.get("/")
def home():
    return {
        "message": "Music Recommendation Agent is running.",
        "usage": "POST /chat with JSON: {\"message\": \"Give me 5 sad songs\"}"
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    if not request.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    try:
        answer = run_agent(request.message.strip())
        return ChatResponse(response=answer)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
