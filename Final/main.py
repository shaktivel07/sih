from utils import GeoKrishi
import asyncio

"""
async def main():
    b = AgriBrain()
    data = await b.get_weather_data(10.88, 78.68)
    print(data)

asyncio.run(main())
"""

a = GeoKrishi("1234567890")
print("Model response : ", a.processQuery("Hi, I'm a farmer at erode"))
print("Model response : ", a.processQuery("What's weather here"))
print("Model response : ", a.processQuery("What disease in this plant photo in potato_eb.jpg"))

#a.processQuery("What's my name?")
