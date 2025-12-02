import logging
import random
import asyncio
from datetime import datetime
from dotenv import load_dotenv

from livekit.agents import (
    Agent,
    AgentSession,
    JobContext,
    JobProcess,
    RoomInputOptions,
    WorkerOptions,
    cli,
    tokenize,
    function_tool,
    RunContext
)

from livekit.plugins import murf, silero, google, deepgram, noise_cancellation
from livekit.plugins.turn_detector.multilingual import MultilingualModel

logger = logging.getLogger("improv-agent")
load_dotenv(".env.local")

# --- SCENARIOS ---
SCENARIOS = [
    "You are a barista who must tell a customer their latte is actually a portal to another dimension.",
    "You are a time-traveling tour guide explaining smartphones to someone from the 1800s.",
    "You are a restaurant waiter who must calmly tell a customer that their order has escaped the kitchen."
]

class ImprovAssistant(Agent):
    def __init__(self):
        super().__init__(
            instructions="""
            You are the host of "Improv Battle".
            
            YOUR ONLY JOB:
            1. When the user says "Start" or "Next", call the tool `next_scenario`.
            2. **Read the EXACT text returned by the tool.** Do not summarize it.
            3. Listen to the user's improv.
            4. When the user says "End scene", call the tool `end_scene`.
            5. **Read the EXACT text returned by the tool.**
            """
        )
        self.current_round = 0
        self.max_rounds = 3

    @function_tool
    async def next_scenario(self, ctx: RunContext):
        """Generates the next round's script."""
        if self.current_round >= self.max_rounds:
            return "The show is over! You did great. Thanks for playing!"

        self.current_round += 1
        scenario = random.choice(SCENARIOS)
        
        return f"Round {self.current_round}. Here is your scenario: {scenario} ... Action! Begin improvising now."

    @function_tool
    async def end_scene(self, ctx: RunContext, performance_text: str):
        """Reacts to the scene."""
        reaction = random.choice([
            "That was hilarious! Good job.",
            "I loved the commitment there. Very funny.",
            "Nice work! You really sold that character."
        ])
        
        return f"HOST SAYS: {reaction}. ... Say 'Next' when you are ready for the next round."

def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()

async def entrypoint(ctx: JobContext):
    ctx.log_context_fields = {"room": ctx.room.name}

    session = AgentSession(
        # Speech-to-text (STT) is your agent's ears, turning the user's speech into text that the LLM can understand
        # See all available models at https://docs.livekit.io/agents/models/stt/
        stt=deepgram.STT(model="nova-2-general"),
        # A Large Language Model (LLM) is your agent's brain, processing user input and generating a response
        # See all available models at https://docs.livekit.io/agents/models/llm/
        llm=google.LLM(model="gemini-2.5-flash"),
        # Text-to-speech (TTS) is your agent's voice, turning the LLM's text into speech that the user can hear
        # See all available models as well as voice selections at https://docs.livekit.io/agents/models/tts/
        tts=murf.TTS(
        # VAD and turn detection are used to determine when the user is speaking and when the agent should respond
        # See more at https://docs.livekit.io/agents/build/turns
            voice="en-US-matthew",
            style="Conversational", 
            tokenizer=tokenize.basic.SentenceTokenizer(min_sentence_len=2),
            text_pacing=True
        ),
        turn_detection=MultilingualModel(),
        vad=ctx.proc.userdata["vad"],
    )
    
    # # Add a virtual avatar to the session, if desired
    # # For other providers, see https://docs.livekit.io/agents/models/avatar/
    # avatar = hedra.AvatarSession(
    #   avatar_id="...",  # See https://docs.livekit.io/agents/models/avatar/plugins/hedra
    # )
    # # Start the avatar and wait for it to join
    # await avatar.start(session, room=ctx.room)

    # Start the session, which initializes the voice pipeline and warms up the models

    await session.start(
        agent=ImprovAssistant(),
        room=ctx.room,
        room_input_options=RoomInputOptions(
            noise_cancellation=noise_cancellation.BVC(),
        ),
    )
    
    # Join the room and connect to the user
    await ctx.connect()

if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint, prewarm_fnc=prewarm))