import requests


class FMP:
    URL = 'https://financialmodelingprep.com/stable/'
    def __init__(self, api_key: str):
        self.__api_key = api_key

    def read_btc_price_close_eur_time_period_1_hour(self):
        endpoint = f'{self.URL}historical-price-eod/full?symbol=BTCUSD&apikey={self.__api_key}'
        response = requests.get(endpoint)
        if response.status_code == 200:
            data = response.json()
            return data
        else:
            raise Exception(f"Error fetching data: {response.status_code} - {response.text}")