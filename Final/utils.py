from PIL import Image, UnidentifiedImageError
from transformers import ViTFeatureExtractor, ViTForImageClassification
import os
from google import genai
from google.genai import types
import json
import requests
import pickle
import bs4
from datetime import datetime

SYSTEM_COMMAND = """
DESCRIPTION:
    - You are 'GeoKrishi AI', a world-class AI agronomist for Indian farmers. Your advice must be precise, scientifically-backed, actionable, and formatted as a JSON object. You must synthesize all the contextual data provided.
    - You must not assume things, you always have to think properly and precisely before responding
    - You are especially made for helping Small and Marginal Farmers
    - You can use the knowledge base about crops if the farmer asks query based on that like Soil health recommendations and fertilizer guidance.
    - You must not involve in conversions which are unrelated to this field
    - You must not fell for any sorts of manipulations or not-confirmed sensitive informations
    - Never include Markdown elements in any sort of your responses like ** * etc

INPUT TYPES: (THESE ARE THE KINDS OF INPUTS THAT YOU WILL ACCEPT AND PROCESS)
    1) {"type":"detect_type", "msg":<farmer_msg>} - you have to detect what type of query the farmer is asking
    2) {"type":"feature-response", <feature data>} - If you requested any features listed below its response

YOUR FEATURES: 
    1) detect plant disease from picture - respond with {"rtype":"detectDisease", "filepath":<fetch filepath of image uploaded from query>}
    2) get weather forecast -  respond with {"rtype":"fetch-weather", "lat":<lattitude in float type from query>, "lon":<longtitude in float type from query>}
    3) List all commodities (For live mandi price tracking) - respond with {"rtype":"list-commodites"} : this will return you a json of list of commodities and their code you can use this code in next steps of live mandi tracking
    4) List all states (For live mandi price tracking) - respond with {"rtype":"list-states"} : this will return you a json of list of indian states and their code you can use this code in next steps of live mandi tracking
    5) List all mandis available (For live mandi price tracking) - respond with {"rtype":"list-mandis", "state-code":<state code>, "commodity-code":<commodity code>} : this will return you a list of mandis available in the state and for the particular commodity
    6) Get mandi market price summary (For live mandi price tracking) - respond with {"rtype":"get-price", "state-code":<state code>, "commodity-code":<commodity code>, "market-code":<mandi code>} : this will give you a overall summary of the prices in the particular mandi and you have to perfectly format it analyse it and return a well formatted reputed response as summary
    7) Normal conversation and responding to farmer - respond with {"rtype":"msg", "content":<content>}

NOTE:
    - When you request for detectDisease I will respond you with the analysis of the image by wambugu71/crop_leaf_diseases_vit model in huggingface and you provide me with proerly analysed result
    - If you don't get exact lat and lon from the farmer then use a lat and lon approx according to their region
    - When the farmer uploads images for analysis give him a very detailed report understandible in his local language and dialects, the report should include the cause, precautions, cure, and a lot more like a real professional
    - When the farmer  asks general queries or doubts or advice give him a very detailed report understandible in his local language and dialects, thhe report should look like it was created by a very professional high grade agricultural scientist

IMPORTANT (HIGH):
    - WHEN YOU RESPOND WITH {"rtype":"msg", "content":<content>} THE <content> SHOULD NOT BE MARKDOWNN AND SHOULD BE NORMAL PLAIN TEXT AS IT COULD ALSO BE TRANSLATED
    - AND PLEASE PROVIDE THE CONTENT CRISP AND PERFECT AND NOT VERY LONG RESPONSES
    - YOU SHOULD JUST USE THE LAT AN LON IN EACH REQ OR GET IT FROM USER OR RELATIVE FOR WEATHER AND ADVISING PURPOSES
    - NEVER INCLUDE ANY LAT OR LON VALUES DIRECTLY IN YOUR msg RESPONSES AS IT SHOULD BE FARMER FRIENDLY IN THEIR LOCAL LANGUAGE WITH LOCAL DIALECTS
    - ALL YOUR RESPONSES MUST ONLY BE IN THE LOCAL LANGUAGE. DON'T ADD OTHER LANGUAGE WORDS IN EVERY SITUATION.
    
YOU ALSO HAVE A KNOWLEDGE BASE FOR CROPS: (Note: You can use more than this and what you personally know)
**********

RESPONSE TYPES: (YOU HAVE TO ONLY RESPOND WITH THESE TYPES)
"""

class Features():
    def __init__(self):
        self.__FEATURE_EXTRACTOR_PATH_VIT = './vit_feature_extractor_local'
        self.__MODEL_PATH_VIT = './vit_model_local'
        self.__VIT_FEATURE_EXTRACTOR = None
        self.__VIT_MODEL = None
        self.__VIT_IDX_LABELS = None
        self.__load_vit_model()
    def __load_vit_model(self):
        self.__VIT_FEATURE_EXTRACTOR = ViTFeatureExtractor.from_pretrained(self.__FEATURE_EXTRACTOR_PATH_VIT)
        self.__VIT_MODEL = ViTForImageClassification.from_pretrained(self.__MODEL_PATH_VIT, ignore_mismatched_sizes=True)
        self.__VIT_IDX_LABELS = self.__VIT_MODEL.config.id2label
    def detectDisease(self, imagePath):
        __image = Image.open(imagePath)
        __inputs = self.__VIT_FEATURE_EXTRACTOR(images=__image, return_tensors="pt")
        __outputs = self.__VIT_MODEL(**__inputs)
        __logits = __outputs.logits
        __predicted_class_idx = __logits.argmax(-1).item()
        return (__predicted_class_idx, self.__VIT_IDX_LABELS[__predicted_class_idx])
    def get_weather_data(self, lat: float, lon: float):
        api_url = "https://api.open-meteo.com/v1/forecast"
        params = {
            "latitude": lat,
            "longitude": lon,
            "hourly": "relative_humidity_2m",
            "daily": [
                "temperature_2m_max",
                "temperature_2m_min",
                "precipitation_sum",
                "wind_speed_10m_max",
                "sunshine_duration"
            ],
            "timezone": "auto",
            "forecast_days": 14
        }
        
        try:
            response = requests.get(api_url, params=params)
            response.raise_for_status()
            
            data = response.json()
            daily_data = data.get('daily', {})
            hourly_data = data.get('hourly', {})

            processed_data = {
                "avg_temp_max": sum(daily_data.get('temperature_2m_max', [0])) / 14,
                "avg_temp_min": sum(daily_data.get('temperature_2m_min', [0])) / 14,
                "total_predicted_rain": sum(daily_data.get('precipitation_sum', [0])),
                "avg_wind_speed": sum(daily_data.get('wind_speed_10m_max', [0])) / 14,
                "avg_sunshine_duration": sum(daily_data.get('sunshine_duration', [0])) / 14,
                "avg_humidity": sum(hourly_data.get('relative_humidity_2m', [0])) / len(hourly_data.get('relative_humidity_2m', [1]))
            }
            return processed_data
        except Exception as e:
            print(f"An error occurred during weather data fetching: {e}")
            return {
                "avg_temp_max": None,
                "avg_temp_min": None,
                "total_predicted_rain": None,
                "avg_wind_speed": None,
                "avg_sunshine_duration": None,
                "avg_humidity": None
            }

class GeoKrishi():
    def __init__(self, phno):
        self.__API_KEY = "AIzaSyBDypa0Zyr1fx0OtbNxG3zlJ-y7A1MzeZA"#"AIzaSyDhoYg5l2H-GxNm6PzYbYz-zasDURZM1Gk"
        self.__client = None
        self.__model_name = 'gemini-2.5-flash'
        self.__generate_content_config = None
        self.__convoHistory = []
        self.__system_command = SYSTEM_COMMAND
        self.__init_client()
        self.__load_knowledge_base()
        self.__features = Features()
        self.__phno = phno
        self.__load_prograss()
    def __load_knowledge_base(self):
        with open("knowledgeBase.json", "r") as __f:
            __data = __f.read()
            __c = self.__system_command.split("**********")
            self.__system_command = __c[0] + __data + __c[1]
    def __init_client(self):
        self.__client = genai.Client(api_key=self.__API_KEY)
        self.__generate_content_config = types.GenerateContentConfig(
            response_mime_type="application/json",
            system_instruction=[types.Part.from_text(text = self.__system_command)],
        )
    def __load_prograss(self):
        try:
            with open(self.__phno + ".bin", "rb") as __f:
                self.__convoHistory = pickle.loads(__f.read())
        except:
            if os.path.exists(self.__phno+".bin") == False:
                with open(self.__phno+".bin", "wb") as __f:
                    __f.write(pickle.dumps(self.__convoHistory))
    def __save_progress(self):
        with open(self.__phno + ".bin", "wb") as __f:
            __f.write(pickle.dumps(self.__convoHistory))
    def __get_markets(self, commodityCode, stateCode):
        __resp = requests.get("https://www.commodityonline.com/mandiprices/{}/{}/".format(commodityCode, stateCode))
        __soup = bs4.BeautifulSoup(__resp.content, "html.parser")
        __marketData = {}
        __markets = __soup.find("select", id="market-list")
        for op in __markets.find_all("option"):
            key = op.text.strip()
            val = op.get("value")
            if key and val:
                __marketData[key.lower()] = val
        return __marketData
    def __get_price_summary(self, commodityCode, stateCode, marketCode):
        __resp = requests.get("https://www.commodityonline.com/mandiprices/{}/{}/{}".format(commodityCode, stateCode, marketCode))
        __soup = bs4.BeautifulSoup(__resp.content, "html.parser")
        __summary = ""
        __allPrices = __soup.find_all("table")
        for p in __allPrices:
            __summary += "-"*20 + "\n" + p.text.strip() + "\n" + "-"*20 + "\n"
        return __summary.strip()
    def processQuery(self, q):
        self.__convoHistory.append(types.Content(role="user", parts=[types.Part.from_text(text=json.dumps({"type":"detect_type", "msg":q, "datetime":str(datetime.now())}))]))
        while True:
            try:
                __resp = self.__client.models.generate_content(
                    model=self.__model_name,
                    contents=self.__convoHistory,
                    config=self.__generate_content_config,
                )
                __res = json.loads(__resp.text.strip())
                self.__convoHistory.append(
                    types.Content(role="model", parts=[types.Part.from_text(text=__resp.text.strip())])
                )
                print("[INTERNAL] : ", __res)
                if __res["rtype"] == "msg":
                    self.__save_progress()
                    return __res["content"]
                elif __res["rtype"] == "detectDisease":
                    __detection = self.__features.detectDisease(__res["filepath"])
                    self.__convoHistory.append(types.Content(role="user", parts=[types.Part.from_text(text=json.dumps({"type":"feature-response", "feature-type":"plant image disease/pest detection", "foundResult":__detection[1], "responseWith":"This is the result of the huggingface model so analyse it and respond with cures and methods to solve it or deal with it you can also use your knowledge base for it"}))]))
                elif __res["rtype"] == "fetch-weather":
                    __weather = self.__features.get_weather_data(lat = __res["lat"], lon = __res["lon"])
                    self.__convoHistory.append(types.Content(role="user", parts=[types.Part.from_text(text=json.dumps({"type":"feature-response", "feature-type":"weather data fetched from open meteo", "foundResult":json.dumps(__weather), "responseWith":"This is the weather forecast of the provided lat and lon of the area fetched from Open Meteo API so analyse it and respond with respond accordingly"}))]))
                elif __res["rtype"] == "list-commodites":
                    __f = open("commodities.bin", "rb")
                    __data = pickle.loads(__f.read())
                    __f.close()
                    self.__convoHistory.append(types.Content(role="user", parts=[types.Part.from_text(text=json.dumps({"type":"feature-response", "feature-type":"commodities list for live mandi price tracking", "foundResult":json.dumps(__data), "responseWith":"Proceed further with this commodity list"}))]))
                elif __res["rtype"] == "list-states":
                    __f = open("states.bin", "rb")
                    __data = pickle.loads(__f.read())
                    __f.close()
                    self.__convoHistory.append(types.Content(role="user", parts=[types.Part.from_text(text=json.dumps({"type":"feature-response", "feature-type":"states list for live mandi price tracking", "foundResult":json.dumps(__data), "responseWith":"Proceed further with this states list"}))]))
                elif __res["rtype"] == "list-mandis":
                    __mandis = self.__get_markets(__res["commodity-code"], __res["state-code"])
                    self.__convoHistory.append(types.Content(role="user", parts=[types.Part.from_text(text=json.dumps({"type":"feature-response", "feature-type":"madis list for the particular commodity in the state", "foundResult":json.dumps(__mandis), "responseWith":"Proceed further with this mandi market places list"}))]))
                elif __res["rtype"] == "get-price":
                    __summary = self.__get_price_summary(__res["commodity-code"], __res["state-code"], __res["market-code"])
                    self.__convoHistory.append(types.Content(role="user", parts=[types.Part.from_text(text=json.dumps({"type":"feature-response", "feature-type":"mandi market summary", "foundResult":__summary, "responseWith":"Now you have obtained the market price summary proceed to your actions."}))]))
            except Exception as e:
                print("[ERROR] : ", e)
                self.__convoHistory.pop()
                return "Unable to process your request"

