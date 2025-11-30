import logging
import json
import os
import uuid
from datetime import datetime
from dotenv import load_dotenv

from livekit.agents import (
    Agent,
    AgentSession,
    JobContext,
    JobProcess,
    MetricsCollectedEvent,
    RoomInputOptions,
    WorkerOptions,
    cli,
    metrics,
    tokenize,
    function_tool,
    RunContext
)
from livekit.plugins import murf, silero, google, deepgram, noise_cancellation
from livekit.plugins.turn_detector.multilingual import MultilingualModel

logger = logging.getLogger("ecommerce-agent")
load_dotenv(".env.local")

# --- 1. SECURE PATH SETUP ---
# This finds your shared-data folder automatically
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "shared-data")
CATALOG_PATH = os.path.join(DATA_DIR, "catalog.json")
ORDERS_PATH = os.path.join(DATA_DIR, "orders.json")

print(f"--- DEBUG: Looking for files in: {DATA_DIR} ---")

# Load catalog once at startup
try:
    with open(CATALOG_PATH, "r") as f:
        CATALOG = json.load(f)
    print(f"✅ Catalog Loaded: {len(CATALOG)} items found.")
except Exception as e:
    print(f"❌ CRITICAL ERROR: Could not load catalog.json! {e}")
    CATALOG = []

def save_order_to_file(order):
    """Helper function to save order to JSON file safely."""
    try:
        if os.path.exists(ORDERS_PATH):
            with open(ORDERS_PATH, "r") as f:
                try:
                    all_orders = json.load(f)
                except:
                    all_orders = []
        else:
            all_orders = []

        all_orders.append(order)

        with open(ORDERS_PATH, "w") as f:
            json.dump(all_orders, f, indent=2)
        print(f"✅ Order saved to orders.json")
    except Exception as e:
        print(f"❌ Error saving order: {e}")

class Assistant(Agent):
    def __init__(self):
        super().__init__(
            instructions="""
            You are a voice-based Shopping Assistant following the Agentic Commerce Protocol (ACP).
            
            YOUR JOB:
            1. **Search:** When user asks for items (e.g. "mugs", "hoodie"), call `list_products` with their search text.
            2. **Order:** When user confirms an item, call `create_order`.
            3. **Confirm:** Read back the order details clearly.
            
            IMPORTANT:
            - If `list_products` returns items, read their names and prices.
            - If it returns nothing, apologize.
            """
        )

    @function_tool
    async def list_products(self, ctx: RunContext, search_text: str):
        """
        Searches the catalog for products matching the text (name, category, or color).
        Example inputs: "mugs", "black hoodie", "blue".
        """
        print(f"\n🔎 SEARCHING FOR: '{search_text}'")
        
        results = []
        query = search_text.lower().strip()
        
        # Simple singularization (remove trailing 's')
        if query.endswith('s'):
            query_singular = query[:-1]
        else:
            query_singular = query

        for item in CATALOG:
            # Create a big string of all item details to search inside
            # We add category, color, and name together
            item_data = f"{item.get('name', '')} {item.get('category', '')} {item.get('color', '')}".lower()
            
            # Check if query matches anything in the item data
            if query in item_data or query_singular in item_data:
                results.append(item)

        print(f"✅ FOUND: {len(results)} items")
        return results

    @function_tool
    async def create_order(self, ctx: RunContext, product_id: str, quantity: int = 1):
        """Creates an order for a specific product ID."""
        print(f"🛒 ORDERING: {product_id} x {quantity}")
        
        # Find the product in the loaded catalog
        product = next((p for p in CATALOG if p["id"] == product_id), None)
        
        if not product:
            return "Error: Product ID not found in catalog."

        total = product["price"] * quantity
        
        # Create Order Object
        order = {
            "order_id": f"ORD-{uuid.uuid4().hex[:6]}",
            "product_id": product_id,
            "product_name": product["name"],
            "quantity": quantity,
            "total_amount": total,
            "currency": product["currency"],
            "created_at": datetime.utcnow().isoformat()
        }
        
        # Save to file
        save_order_to_file(order)
        
        return f"Order Placed Successfully! ID: {order['order_id']}. Total: {total} {product['currency']}"
    
    # To add tools, use the @function_tool decorator.
    # Here's an example that adds a simple weather tool.
    # You also have to add `from livekit.agents import function_tool, RunContext` to the top of this file
    # @function_tool
    # async def lookup_weather(self, context: RunContext, location: str):
    #     """Use this tool to look up current weather information in the given location.
    #
    #     If the location is not supported by the weather service, the tool will indicate this. You must tell the user the location's weather is unavailable.
    #
    #     Args:
    #         location: The location to look up weather information for (e.g. city name)
    #     """
    #
    #     logger.info(f"Looking up weather for {location}")
    #
    #     return "sunny with a temperature of 70 degrees."


def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()


async def entrypoint(ctx: JobContext):
    # Logging setup
    # Add any other context you want in all log entries here
    ctx.log_context_fields = {
        "room": ctx.room.name,
    }

    # Set up a voice AI pipeline using OpenAI, Cartesia, AssemblyAI, and the LiveKit turn detector
    session = AgentSession(
        # Speech-to-text (STT) is your agent's ears, turning the user's speech into text that the LLM can understand
        # See all available models at https://docs.livekit.io/agents/models/stt/
        stt=deepgram.STT(model="nova-3"),
        # A Large Language Model (LLM) is your agent's brain, processing user input and generating a response
        # See all available models at https://docs.livekit.io/agents/models/llm/
        llm=google.LLM(
                model="gemini-2.5-flash",
            ),
        # Text-to-speech (TTS) is your agent's voice, turning the LLM's text into speech that the user can hear
        # See all available models as well as voice selections at https://docs.livekit.io/agents/models/tts/
        tts=murf.TTS(
                voice="en-US-matthew", 
                style="Conversation",
                tokenizer=tokenize.basic.SentenceTokenizer(min_sentence_len=2),
                text_pacing=True
            ),
        # VAD and turn detection are used to determine when the user is speaking and when the agent should respond
        # See more at https://docs.livekit.io/agents/build/turns
        turn_detection=MultilingualModel(),
        vad=ctx.proc.userdata["vad"],
        # allow the LLM to generate a response while waiting for the end of turn
        # See more at https://docs.livekit.io/agents/build/audio/#preemptive-generation
        preemptive_generation=True,
    )

    # To use a realtime model instead of a voice pipeline, use the following session setup instead.
    # (Note: This is for the OpenAI Realtime API. For other providers, see https://docs.livekit.io/agents/models/realtime/))
    # 1. Install livekit-agents[openai]
    # 2. Set OPENAI_API_KEY in .env.local
    # 3. Add `from livekit.plugins import openai` to the top of this file
    # 4. Use the following session setup instead of the version above
    # session = AgentSession(
    #     llm=openai.realtime.RealtimeModel(voice="marin")
    # )

    # Metrics collection, to measure pipeline performance
    # For more information, see https://docs.livekit.io/agents/build/metrics/
    usage_collector = metrics.UsageCollector()

    @session.on("metrics_collected")
    def _on_metrics_collected(ev: MetricsCollectedEvent):
        metrics.log_metrics(ev.metrics)
        usage_collector.collect(ev.metrics)

    async def log_usage():
        summary = usage_collector.get_summary()
        logger.info(f"Usage: {summary}")

    ctx.add_shutdown_callback(log_usage)

    # # Add a virtual avatar to the session, if desired
    # # For other providers, see https://docs.livekit.io/agents/models/avatar/
    # avatar = hedra.AvatarSession(
    #   avatar_id="...",  # See https://docs.livekit.io/agents/models/avatar/plugins/hedra
    # )
    # # Start the avatar and wait for it to join
    # await avatar.start(session, room=ctx.room)

    # Start the session, which initializes the voice pipeline and warms up the models
    await session.start(
        agent=Assistant(),
        room=ctx.room,
        room_input_options=RoomInputOptions(
            # For telephony applications, use `BVCTelephony` for best results
            noise_cancellation=noise_cancellation.BVC(),
        ),
    )

    # Join the room and connect to the user
    await ctx.connect()


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint, prewarm_fnc=prewarm))
