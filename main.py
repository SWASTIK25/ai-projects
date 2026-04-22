from dotenv import load_dotenv

load_dotenv()

from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langsmith import traceable

MAX_ITERATIONS = 5
MODEL = "qwen3.5:9b"


@tool
def get_product_price(product: str) -> float:
    """Look up the price of a product in the catalog."""
    print(f"Looking up price for {product}...")
    prices = {"laptop": 999.99, "phone": 499.99, "headphones": 199.99}
    return prices.get(product, 0.0)


@tool
def get_product_availability(price: float, discount_tier: str) -> float:
    """Apply a discount tier to the price and return the discounted price.
    available discount tiers are "gold","silver" and "bronze"."""

    print(f"Applying discount for {discount_tier} tier...")

    discount_percentage = {"bronze": 0.05, "silver": 0.10, "gold": 0.15}
    discount = discount_percentage.get(discount_tier, 0.0)
    discounted_price = price * (1 - discount)
    return discounted_price


@traceable(name="LangChain Shopping Agent")
def run_agent(query: str):
    tools = [get_product_price, get_product_availability]
    tool_dect = {tool.name: tool for tool in tools}
    llm = init_chat_model(f"ollama:{MODEL}", temperature=0)
    llm_with_toolskit = llm.bind_tools(tools)
    print("Running agent...")
    print(f"Query: {query}")
    print("=" * 60)
    messages = [
        SystemMessage(
            "You are a helpful shopping assistant. "
            "you have access to a product catalog and can apply discounts based on customer loyalty tiers. "
            "STRICT RULES - you must follow these eactly: \n"
            "1. Never guess or assume any product price. "
            "you MUST call get_product_price first to get the real price.\n"
            "2. Only call apply_discount AFTER you have received a price from get_product_price. pass the exact price. \n"
            "return by get_product_rpice - do NOT pass a made-up number. \n"
            "3. Only apply one discount tier per product. \n"
            "4. Never calcualt ediscount manually. Always use the get_product_availability tool to apply the discount. \n"
        ),
        HumanMessage(query),
    ]
    for _ in range(MAX_ITERATIONS):
        response = llm_with_toolskit.invoke(messages)
        print(f"Agent: {response.text}")
        if response.tool_calls:
            print(f"Tool call detected: {response.tool_calls}")
            for tool_call in response.tool_calls:
                tool_name = tool_call["name"]
                tool_args = tool_call["args"]
                tool_id = tool_call["id"]
                tool_func = tool_dect.get(tool_name)
                print(f"Tool call detected: {tool_name} with args {tool_args}")
                tool_to_use = tool_dect.get(tool_name)
                if tool_to_use is None:
                    print(f"Tool {tool_name} not found.")
                    continue
                observation = tool_to_use.invoke(tool_args)
                print(f"Tool {tool_name} returned: {observation}")
                messages.append(response)
                messages.append(ToolMessage(content=observation, tool_call_id=tool_id))
        else:
            print("No more tool calls. Agent has completed its task.")
            break
    print("Error: Agent did not complete the task within the maximum iterations. ")
    return None 

def main():
    print("Fatching data....")
    run_agent('What is the price of a laptop after applying a gold discount?')
   


if __name__ == "__main__":
    main()
