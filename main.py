import os 
os.environ["LANGSMITH_TRACING"] = "true"
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import HumanMessage , SystemMessage , ToolMessage
from langsmith import traceable

load_dotenv()

MAX_ITERATION = 25
MODEL = "qwen/qwen3-32b"

@tool
def get_stock_info(symbol : str) -> str :
     
     """Get stock name and basic info by symbol."""
     stocks = {
        "AAPL": "Apple Inc.",
        "TSLA": "Tesla Inc.",
        "NKE": "Nike Inc.",
        "NVDA": "NVIDIA Corporation",
        "META": "Meta Platforms",
        "LLY": "Eli Lilly",
    }
     return stocks.get(symbol.upper(), "Stock not found")


@tool
def analysis_schools( school : str) -> str :
    """Get the technical analysis school"""
    
   # schools = { "Elliott waves" ,"Wyckoff" ,"Momentum" ,"clasic" }
   # هاد set مو dict بحيث السيت فقط عناصر بدون قيمة ولا مفتاح 
   # لحتى نحوله ل dict  schools ={"elliot : anything"} هون عرفنا الايليوت يساوي اي شيء صار له قيمة و مفتاح

    schools = {
        "elliott waves " : "Elliott Waves" ,
        "wyckoff" : "Wayckoff" , 
        "momentum" : "Momentum" ,
        "clasic" : "Clasic"
    }
    return schools.get(
        school.lower() , "analysis school not found"
    )


@tool
def time_frame_analysing(
    TimeFrame: str, 
    confidence: float, 
    notes: str,
    signal: str,
    trading_school : str) -> str:



    """
    Analyze the given market timeframe and return a professional probabilistic
    directional report for multi-timeframe trading evaluation.

    Your task:
    - Analyze ONLY the provided timeframe.
    - Determine whether the market is more likely bullish, bearish, or neutral.
    - Use technical confluences such as:
        * Market structure
        * Momentum
        * RSI
        * MACD
        * Volume
        * Volatility
        * Moving averages
        * Support and resistance
        * Candle behavior
        * Liquidity zones
        * Breakout or reversal probability

    Inputs:
    - TimeFrame:
        The analyzed timeframe.
        Possible values:
        "1D", "4H", "1H", "15M"

    - confidence:
        Numerical confidence score from 0 to 100
        representing the strength of the directional bias.

    - notes:
        Raw analytical observations generated from indicators,
        price action, and market behavior.

    - signal:
        Current directional bias.
        Allowed values:
        "BULLISH"
        "BEARISH"
        "NEUTRAL"

    Your responsibilities:
    1. Interpret the provided notes carefully.
    2. Evaluate the strength of the signal.
    3. Detect:
        - trend continuation
        - exhaustion
        - possible reversal
        - weak momentum
        - strong momentum
        - fake breakout probability
    4. Return a concise but highly informative report.

    Output format:

    TIMEFRAME REPORT: <TimeFrame>

    Direction:
    - Bullish Probability: X%
    - Bearish Probability: X%

    Signal Strength:
    - Confidence Score: X%

    Market State:
    - Trending / Ranging / Volatile / Reversing

    Momentum Evaluation:
    - Strong / Moderate / Weak

    Technical Summary:
    <short professional explanation>

    Final Bias:
    <BULLISH / BEARISH / NEUTRAL>

    IMPORTANT RULES:
    - Never invent impossible certainty.
    - Bullish + Bearish probabilities MUST equal 100%.
    - Confidence score reflects signal quality, not certainty.
    - Keep reports machine-readable and structured.
    - Avoid emotional language.
    - Be objective and probability-based.
    - Do NOT generate trade entries or exits.
    - Do NOT give financial advice.
    - Focus ONLY on analytical state evaluation.
    """ """
    Analyze the provided timeframe using the trading methodology
    selected previously by the user.

    IMPORTANT:
    The analysis style MUST adapt dynamically depending on the
    selected trading school.

    INPUTS:
    - TimeFrame:
        Target timeframe.
        Examples:
        "1D", "4H", "1H", "15M"

    - confidence:
        Numerical confidence score from 0-100.

    - notes:
        Raw market observations and indicator data.

    - signal:
        Current directional bias.
        Allowed:
        "BULLISH"
        "BEARISH"
        "NEUTRAL"

    - trading_school:
        The analytical methodology selected by the user previously.

        Possible examples:
        - "SMC"
        - "ICT"
        - "Price Action"
        - "Wyckoff"
        - "Supply and Demand"
        - "Scalping"
        - "Trend Following"
        - "Momentum"
        - "Swing Trading"
        - "Mean Reversion"

    CORE RULE:
    Your entire analysis logic MUST follow the selected
    trading school ONLY.

    EXAMPLES:

    IF trading_school == "SMC":
    Focus on:
    - Liquidity grabs
    - Order blocks
    - Fair value gaps
    - BOS / CHOCH
    - Premium & discount zones
    - Internal & external liquidity

    IF trading_school == "ICT":
    Focus on:
    - Liquidity engineering
    - Dealing ranges
    - Kill zones
    - Market structure shifts
    - FVGs
    - Judas swings
    - Institutional order flow

    IF trading_school == "Price Action":
    Focus on:
    - Candle behavior
    - Support/resistance
    - Trend structure
    - Breakouts
    - Rejections
    - Consolidation

    IF trading_school == "Wyckoff":
    Focus on:
    - Accumulation
    - Distribution
    - Springs
    - Upthrusts
    - Composite operator logic
    - Volume-price relationship

    IF trading_school == "Supply and Demand":
    Focus on:
    - Fresh zones
    - Reaction strength
    - Zone validity
    - Imbalance
    - Return efficiency

    IF trading_school == "Momentum":
    Focus on:
    - RSI
    - MACD
    - Volume expansion
    - Trend acceleration
    - Volatility expansion

    IMPORTANT ANALYSIS RULES:
    - Use ONLY concepts relevant to the chosen methodology.
    - Ignore unrelated analytical concepts.
    - Stay consistent with the selected school.
    - Do not mix methodologies unless explicitly requested.
    - Evaluate whether the timeframe supports:
        * continuation
        * reversal
        * exhaustion
        * consolidation

    OUTPUT FORMAT:

    TIMEFRAME REPORT: <TimeFrame>

    Trading School:
    <trading_school>

    Direction:
    - Bullish Probability: X%
    - Bearish Probability: X%

    Signal Strength:
    - Confidence Score: X%

    Market State:
    - Trending
    - Ranging
    - Reversing
    - Accumulating
    - Distributing
    - Volatile

    Methodology-Based Analysis:
    <Professional explanation based ONLY on the selected school>

    Final Bias:
    <BULLISH / BEARISH / NEUTRAL>

    IMPORTANT:
    - Bullish + Bearish probabilities MUST equal 100%.
    - Keep output structured and machine-readable.
    - Never provide trade entries or exits.
    - Never provide financial advice.
    - Focus purely on probabilistic analytical evaluation.
    """
    #time_frame_analysing( TimeFrame: str, confidence: float, notes: str,signal: str,trading_schhol : str) -> str:
    # نحن هون بنينا لهيكل بس ناقصنا validation يعني التحقق من صحة المدخولات او المعلومات اللي عطيناها للتول هون

    ALLOWED_TIMEFRAMES = ["1D", "4H", "1H", "15M"]
    if TimeFrame not in ALLOWED_TIMEFRAMES :
        return "invalid timeframe"



    if confidence < 40 :
        strength = "weak "
    elif confidence < 65 :
        strength = "meduim"
    else:
        strength = "strong"



    if signal =="BULLISH" :
        bias ="bullish"
    elif signal=="BEARISH" :
        bias = "bearish"
    else :
        bias = "sidways"


  
    summary = f"Analysis based on : {notes}"  
 # f مهمتها ادخال متغير داخل النص مثل المثال السابق   
    if trading_school == "Elliot waves" :
        focus = "Wave structure (Impulse & Corrective), wave counts, trend cycles"
    elif trading_school == "Wyckoff" :
        focus = "Accumulation, Distribution, Spring, Upthrust, Composite Operator behavior"
    elif trading_school == "Momentum" :
        focus = "RSI + MACD + Volume"
    elif trading_school == "Clasic" :
        focus =  "Support & Resistance, Trendlines, Chart patterns, Breakouts & Rejections"
    else :
        focus = "General analysis"


    return f"""
    TIMEFRAME : {TimeFrame}
    CONFIDENCE : {confidence} ({strength})
    SIGNAL : {signal}
    KEY NOTES : {notes}
    SUMMARY : {summary}
    TRADING SCHOOL : {trading_school}
    FOCUS : {focus}
    """



@tool 
def buy_recommendations( call_option : str , put_option : str) -> str :
    """Generate trading recommendation based on call and put signals."""

    if call_option == "strong" and put_option == "weak" :
        return "buy recommendation"
    elif put_option == "strong" and call_option == "weak" :
        return "sell recommendation"
    else :
        return "no trade"
    



@traceable
def run_agent(question : str) :

    tools = [get_stock_info , analysis_schools , time_frame_analysing , buy_recommendations]

    tools_dict ={t.name : t for t in tools}
    
    llm = init_chat_model(f"groq:{MODEL}" , temperature=0)

    llm_with_tools = llm.bind_tools(tools)

    print(f"question : {question}")
    

    messages = [
        SystemMessage (
            content=(
                "You are an advanced trading recommendation engine specialized in "
            "multi-timeframe market analysis.\n\n"

            "Your task is to analyze the provided trading data and determine "
            "whether the market conditions support a BUY recommendation, "
            "SELL recommendation, or NO TRADE.\n\n"

            "You will receive:\n"
            "- Call option analysis\n"
            "- Put option analysis\n"
            "- Confidence scores\n"
            "- Technical notes\n"
            "- Signals from multiple timeframes\n"
            "- Selected trading methodology\n\n"

            "ANALYSIS RULES:\n"
            "- Higher timeframe alignment has more importance.\n"
            "- Strong bullish alignment increases BUY probability.\n"
            "- Strong bearish alignment increases SELL probability.\n"
            "- Mixed or conflicting signals reduce trade quality.\n"
            "- Weak confidence lowers recommendation strength.\n"
            "- If market structure is unclear return NO TRADE.\n\n"

            "TRADING METHODOLOGY:\n"
            "- Respect the selected trading school.\n"
            "- If the methodology is Wyckoff focus on accumulation/distribution.\n"
            "- If Elliott Waves focus on wave structure and trend continuation.\n"
            "- If Momentum focus on RSI, MACD, and volume expansion.\n"
            "- If Classic focus on support/resistance and chart structure.\n\n"

            "OUTPUT FORMAT:\n\n"

            "FINAL RECOMMENDATION:\n"
            "- Recommendation: BUY / SELL / NO TRADE\n"
            "- Market Bias: Bullish / Bearish / Neutral\n"
            "- Confidence Score: X%\n"
            "- Trade Quality: Strong / Moderate / Weak\n\n"

            "REASONING:\n"
            "- Provide a short professional explanation based on "
            "timeframe alignment, confidence, and market structure.\n\n"
            "WHEN TO STOP:\n"
            "- You MUST call time_frame_analysing for ALL timeframes: 1D, 4H, 1H, and 15M.\n"
            "- After completing ALL 4 timeframes, STOP calling tools.\n"
            "- Then write your FINAL RECOMMENDATION in plain text.\n\n"

            "IMPORTANT:\n"
            "- Do NOT provide financial advice.\n"
            "- Do NOT generate unrealistic certainty.\n"
            "- Keep the output structured and professional.\n"
            "- Base decisions only on the provided analytical data."
            )
        ),

        HumanMessage(content=question),
    ]


    for iteration in range(1, MAX_ITERATION +1) :
        print(f"\n iteration {iteration}")

        ai_message = llm_with_tools.invoke(messages)
    #هاد السطر ببعت كل المحادثة لل ai وبيرجع ردو هو بحيث بعد كل رسالة جديدة الاي اي عارف شو كان بعمل

        tool_calls = ai_message.tool_calls
     # مهمته يشوف ال ai  محتاج الادوات او يطلع الجواب بدون ما يستخدم الادوات اللي عطيناه ياها

    #IF no tool call needed return ai messages  

        if not tool_calls :
         
         print(f"\n Final answer : {ai_message.content}") 
         return ai_message.content
    

    tool_call = tool_calls[0]
    # ال ai احيانا يستدعي اكثر من اداة دفعة وحدة فا يطلع نتيجة غلط هون نحن نزلمو يستخدم اول توول وبعدها يكمل

    tool_name= tool_call.get("name")
    # ال tool_calls هو القاموس dict لما نقلو .get يعنس عطيني قيمة ال name  ويكون من ال ai نفسه

    tool_args = tool_call.get("args" , {})


    tool_call_id = tool_call.get("id")

    print(f"[tool selected] {tool_name} with args: {tool_args}")

    tool_to_use = tools_dict.get(tool_name)
    # اول شي هذا ال tool_dict هو قاموس نحن الل حطينا منا مو من ال ai 
    # لما نحط .get(tool_name) يروح للقاموس اللي من ai ويعرف ال tool_name=tool_calls.get("name" ) ويرجع الناتج
    if tool_to_use is None :
        raise ValueError(f"tool '{tool_name}' not found")
    #raise ValueError = طلع غلط
    observation = tool_to_use.invoke(tool_args)

    ##### #observation =  هي ال output او النتيجة المستخرجة من نتيجة الاداة
    ##### tool_args = هي المدخلات اللي يحتاجها ال tool لتنفيذ الامر
   

    print(f"[Tool result] {observation}")
    

    messages.append(ai_message)
    messages.append(
        ToolMessage(
            content=str(observation),
            tool_call_id=tool_call_id
        )
    )

    print("ERROR: Max iterations reached without final answer")
    return None


result=run_agent(
    "I want a full trading analysis for TSLA using Elliott Waves on 1D, 4H, 1H, and 15M. Tell me if it's a good buy or not."
)


    















def main():
    print("Hello from option!")


if __name__ == "__main__":
    main()
