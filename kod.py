# Wersja 6.5 - Dostosowana do darmowego hostingu 24/7 na Replit.com

import os
import logging
import configparser
import asyncio
from datetime import datetime, timedelta
from threading import Thread

import requests
import pandas as pd
import pandas_ta as ta
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from telegram import Update, Bot
from telegram.ext import Application, CommandHandler, ContextTypes

# --- Konfiguracja logowania ---
logging.basicConfig(
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    level=logging.INFO
)
logger = logging.getLogger(__name__)

# --- Zmienne Globalne i Konfiguracja ---
CHECK_INTERVAL_SECONDS = 3600  # Sprawdzaj co godzinê (3600 sekund)
BOT_STATE = {
    "position_open": True,  # Zaczynamy z za³o¿eniem, ¿e BTC jest ju¿ kupiony
    "last_signal": "BUY",   # Ostatni sygna³ to KUP (w domyœle)
    "last_notified_price": 0,
    "awaiting_confirmation": False
}
CONFIG_FILE = 'config.ini'

def load_config():
    """£aduje konfiguracjê z pliku lub zmiennych œrodowiskowych (dla Replit)."""
    config = configparser.ConfigParser()
    # Sprawdzenie, czy dzia³amy na Replit (tam u¿ywamy Secrets)
    if 'REPL_ID' in os.environ:
        logger.info("Wykryto œrodowisko Replit. £adowanie konfiguracji z Secrets.")
        config['TelegramBot'] = {
            'bot_token': os.environ.get('BOT_TOKEN'),
            'chat_id': os.environ.get('CHAT_ID')
        }
        config['NewsAPI'] = {
            'gnews_api_key': os.environ.get('GNEWS_API_KEY')
        }
    else: # Dzia³anie lokalne z pliku config.ini
        if not os.path.exists(CONFIG_FILE):
            logger.error(f"Plik konfiguracyjny {CONFIG_FILE} nie zosta³ znaleziony!")
            return None
        config.read(CONFIG_FILE)
    
    # Walidacja
    if not all([config.get('TelegramBot', 'bot_token'), 
                config.get('TelegramBot', 'chat_id'), 
                config.get('NewsAPI', 'gnews_api_key')]):
        logger.error("Brak wszystkich wymaganych kluczy API w konfiguracji.")
        return None
        
    return config

CONFIG = load_config()

# --- Funkcje analityczne ---
def get_crypto_data(symbol='bitcoin', currency='usd', days=90):
    """Pobiera dane historyczne i wolumen z CoinGecko."""
    try:
        # Dane cenowe (OHLC)
        url_ohlc = f"https://api.coingecko.com/api/v3/coins/{symbol}/ohlc?vs_currency={currency}&days={days}"
        res_ohlc = requests.get(url_ohlc)
        res_ohlc.raise_for_status()
        data_ohlc = res_ohlc.json()
        df_ohlc = pd.DataFrame(data_ohlc, columns=['time', 'open', 'high', 'low', 'close'])
        df_ohlc['time'] = pd.to_datetime(df_ohlc['time'], unit='ms')
        df_ohlc.set_index('time', inplace=True)

        # Dane o wolumenie
        url_volume = f"https://api.coingecko.com/api/v3/coins/{symbol}/market_chart?vs_currency={currency}&days={days}&interval=daily"
        res_volume = requests.get(url_volume)
        res_volume.raise_for_status()
        data_volume = res_volume.json()
        df_volume = pd.DataFrame(data_volume['total_volumes'], columns=['time', 'volume'])
        df_volume['time'] = pd.to_datetime(df_volume['time'], unit='ms').dt.date
        df_volume.set_index(pd.to_datetime(df_volume['time']), inplace=True)
        
        # Po³¹czenie ramek danych
        df = df_ohlc.join(df_volume['volume'])
        df.dropna(inplace=True)
        return df
    except requests.RequestException as e:
        logger.error(f"B³¹d pobierania danych z CoinGecko: {e}")
        return None

def get_news_sentiment(api_key, query="bitcoin crypto"):
    """Pobiera wiadomoœci i analizuje ich sentyment."""
    try:
        url = f"https://gnews.io/api/v4/search?q={query}&lang=en&max=10&token={api_key}"
        res = requests.get(url)
        res.raise_for_status()
        articles = res.json().get('articles', [])
        
        if not articles:
            return 0.0

        analyzer = SentimentIntensityAnalyzer()
        total_sentiment = 0
        for article in articles:
            title = article.get('title', '')
            sentiment = analyzer.polarity_scores(title)
            total_sentiment += sentiment['compound']
        
        return total_sentiment / len(articles)
    except requests.RequestException as e:
        logger.error(f"B³¹d pobierania wiadomoœci z GNews: {e}")
        return 0.0

def analyze_data(df, news_sentiment):
    """G³ówna funkcja analityczna, zwraca sygna³ i opis."""
    if df is None or len(df) < 20:
        return "HOLD", "Zbyt ma³o danych do analizy."

    # --- Analiza Techniczna ---
    df.ta.rsi(length=14, append=True)
    df.ta.macd(fast=12, slow=26, signal=9, append=True)
    df.ta.bbands(length=20, append=True)
    df.ta.stoch(k=14, d=3, append=True)
    df['volume_sma'] = df['volume'].rolling(window=20).mean()

    # Pobranie ostatnich wartoœci
    last = df.iloc[-1]
    prev = df.iloc[-2]

    buy_score, sell_score = 0, 0
    reasons = []

    # 1. RSI
    if last['RSI_14'] < 35:
        buy_score += 1
        reasons.append(f"RSI jest niski ({last['RSI_14']:.2f}), co wskazuje na wyprzedanie.")
    if last['RSI_14'] > 65:
        sell_score += 1
        reasons.append(f"RSI jest wysoki ({last['RSI_14']:.2f}), co wskazuje na wykupienie.")

    # 2. MACD
    if last['MACD_12_26_9'] > last['MACDs_12_26_9'] and prev['MACD_12_26_9'] < prev['MACDs_12_26_9']:
        buy_score += 1
        reasons.append("Linia MACD przeciê³a liniê sygna³u od do³u (z³oty krzy¿).")
    if last['MACD_12_26_9'] < last['MACDs_12_26_9'] and prev['MACD_12_26_9'] > prev['MACDs_12_26_9']:
        sell_score += 1
        reasons.append("Linia MACD przeciê³a liniê sygna³u od góry (krzy¿ œmierci).")

    # 3. Bollinger Bands
    if last['close'] < last['BBL_20_2.0']:
        buy_score += 1
        reasons.append("Cena dotknê³a dolnej wstêgi Bollingera.")
    if last['close'] > last['BBU_20_2.0']:
        sell_score += 1
        reasons.append("Cena dotknê³a górnej wstêgi Bollingera.")

    # 4. Stochastic Oscillator
    if last['STOCHk_14_3_3'] < 25 and last['STOCHd_14_3_3'] < 25:
        buy_score += 1
        reasons.append("Oscylator Stochastyczny w strefie wyprzedania.")
    if last['STOCHk_14_3_3'] > 75 and last['STOCHd_14_3_3'] > 75:
        sell_score += 1
        reasons.append("Oscylator Stochastyczny w strefie wykupienia.")

    # 5. Analiza Sentymentu Wiadomoœci
    if news_sentiment > 0.1:
        buy_score += 1
        reasons.append(f"Sentyment wiadomoœci jest pozytywny ({news_sentiment:.2f}).")
    if news_sentiment < -0.1:
        sell_score += 1
        reasons.append(f"Sentyment wiadomoœci jest negatywny ({news_sentiment:.2f}).")
        
    # 6. Analiza Wolumenu
    volume_confirms_buy = last['volume'] > last['volume_sma'] * 1.2
    volume_confirms_sell = last['volume'] > last['volume_sma'] * 1.2
    
    if volume_confirms_buy:
        reasons.append("Wzrost wolumenu potwierdza sygna³ KUPNA.")
    if volume_confirms_sell:
        reasons.append("Wzrost wolumenu potwierdza sygna³ SPRZEDA¯Y.")

    # --- Decyzja ---
    if buy_score >= 3 and volume_confirms_buy:
        final_signal = "BUY"
    elif sell_score >= 3 and volume_confirms_sell:
        final_signal = "SELL"
    else:
        final_signal = "HOLD"

    description = f"**Analiza zakoñczona o {datetime.now().strftime('%H:%M:%S')}**\n"
    description += f"Cena BTC/USDC: ${last['close']:.2f}\n"
    description += f"Wynik: KUP [{buy_score}] vs SPRZEDAJ [{sell_score}]\n\n"
    description += "**Uzasadnienie:**\n" + "\n".join([f"- {r}" for r in reasons])
    
    return final_signal, description

# --- Funkcje Bota Telegram ---
async def send_telegram_message(context: ContextTypes.DEFAULT_TYPE, message: str):
    """Wysy³a wiadomoœæ do zdefiniowanego CHAT_ID."""
    try:
        await context.bot.send_message(
            chat_id=CONFIG.get('TelegramBot', 'chat_id'),
            text=message,
            parse_mode='Markdown'
        )
    except Exception as e:
        logger.error(f"Nie uda³o siê wys³aæ wiadomoœci na Telegram: {e}")

async def perform_check(context: ContextTypes.DEFAULT_TYPE):
    """G³ówna funkcja wywo³ywana cyklicznie."""
    logger.info("Rozpoczynam cykliczne sprawdzanie rynku...")
    
    if BOT_STATE["awaiting_confirmation"]:
        logger.info("Oczekujê na potwierdzenie od u¿ytkownika. Pomijam sprawdzanie.")
        return

    gnews_api_key = CONFIG.get('NewsAPI', 'gnews_api_key')
    
    df = get_crypto_data()
    news_sentiment = get_news_sentiment(gnews_api_key)
    
    if df is not None:
        signal, description = analyze_data(df, news_sentiment)
        current_price = df.iloc[-1]['close']
        
        message_to_send = None
        
        # Logika decyzyjna oparta na stanie
        if signal == "BUY" and not BOT_STATE["position_open"]:
            message_to_send = f"?? **SYGNA£ KUPNA** ??\n\n{description}"
            BOT_STATE["last_signal"] = "BUY"
            BOT_STATE["awaiting_confirmation"] = True
        elif signal == "SELL" and BOT_STATE["position_open"]:
            message_to_send = f"?? **SYGNA£ SPRZEDA¯Y** ??\n\n{description}"
            BOT_STATE["last_signal"] = "SELL"
            BOT_STATE["awaiting_confirmation"] = True
        else:
            logger.info(f"Wygenerowano sygna³ {signal}, ale nie pasuje on do obecnego stanu bota (pozycja otwarta: {BOT_STATE['position_open']}). Brak akcji.")

        if message_to_send:
            await send_telegram_message(context, message_to_send)
            await send_telegram_message(context, "Oczekujê na Twoj¹ reakcjê. U¿yj /potwierdzam lub /ignoruje.")
            BOT_STATE["last_notified_price"] = current_price

# --- Komendy Bota ---
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    BOT_STATE["position_open"] = True # Reset do stanu pocz¹tkowego
    BOT_STATE["awaiting_confirmation"] = False
    BOT_STATE["last_signal"] = "BUY"
    
    welcome_message = (
        "?? **Witaj! Jestem Twoim interaktywnym botem analitycznym.**\n\n"
        "Domyœlnie zak³adam, ¿e **ju¿ posiadasz Bitcoina** i bêdê szuka³ dla Ciebie najlepszego momentu na sprzeda¿.\n\n"
        "**Dostêpne komendy:**\n"
        "`/status` - Sprawdza aktualny stan bota (czy masz pozycjê, jaki sygna³ jest poszukiwany).\n"
        "`/potwierdzam` - Informuje bota, ¿e wykona³eœ sugerowan¹ akcjê (np. sprzeda³eœ BTC).\n"
        "`/ignoruje` - Mówi botowi, ¿e zignorowa³eœ sygna³.\n"
        "`/reset` - Resetuje bota do stanu pocz¹tkowego (masz pozycjê, szukamy sygna³u sprzeda¿y)."
    )
    await update.message.reply_text(welcome_message, parse_mode='Markdown')
    logger.info("Bot uruchomiony lub zresetowany. Stan pocz¹tkowy: pozycja otwarta.")


async def status(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if BOT_STATE["awaiting_confirmation"]:
        state_desc = f"Oczekujê na Twoj¹ decyzjê dotycz¹c¹ sygna³u **{BOT_STATE['last_signal']}**."
    elif BOT_STATE["position_open"]:
        state_desc = "Jesteœ w pozycji (posiadasz BTC). Aktywnie szukam dla Ciebie sygna³u **SPRZEDA¯Y**."
    else:
        state_desc = "Jesteœ poza rynkiem (nie posiadasz BTC). Aktywnie szukam dla Ciebie sygna³u **KUPNA**."
    
    await update.message.reply_text(f"**Aktualny status:**\n{state_desc}", parse_mode='Markdown')

async def potwierdzam(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not BOT_STATE["awaiting_confirmation"]:
        await update.message.reply_text("Nie ma obecnie sygna³u do potwierdzenia.")
        return

    if BOT_STATE["last_signal"] == "SELL":
        BOT_STATE["position_open"] = False
        response = "? **Potwierdzone!**\nPrzyj¹³em, ¿e sprzeda³eœ BTC. Od teraz bêdê szuka³ sygna³u do ponownego KUPNA."
    elif BOT_STATE["last_signal"] == "BUY":
        BOT_STATE["position_open"] = True
        response = "? **Potwierdzone!**\nPrzyj¹³em, ¿e kupi³eœ BTC. Od teraz bêdê szuka³ sygna³u do SPRZEDA¯Y."
    
    BOT_STATE["awaiting_confirmation"] = False
    await update.message.reply_text(response, parse_mode='Markdown')
    logger.info(f"U¿ytkownik potwierdzi³ akcjê {BOT_STATE['last_signal']}. Nowy stan pozycji: {BOT_STATE['position_open']}")


async def ignoruje(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not BOT_STATE["awaiting_confirmation"]:
        await update.message.reply_text("Nie ma obecnie sygna³u do zignorowania.")
        return

    BOT_STATE["awaiting_confirmation"] = False
    response = "? **Zignorowano.**\nOK, zignorowa³em ostatni sygna³. Wracam do analizy rynku w obecnym stanie."
    await update.message.reply_text(response)
    logger.info("U¿ytkownik zignorowa³ ostatni sygna³.")

# --- Utrzymanie aktywnoœci na Replit (Keep-Alive) ---
from flask import Flask
from threading import Thread

app = Flask('')

@app.route('/')
def home():
    return "Bot jest aktywny."

def run_flask():
  app.run(host='0.0.0.0', port=8080)

def keep_alive():
    t = Thread(target=run_flask)
    t.start()
# --- ---

def main() -> None:
    """G³ówna funkcja uruchamiaj¹ca bota."""
    if not CONFIG:
        logger.critical("Nie mo¿na za³adowaæ konfiguracji. Zatrzymujê bota.")
        return

    # Utrzymanie aktywnoœci na Replit
    keep_alive()

    application = Application.builder().token(CONFIG.get('TelegramBot', 'bot_token')).build()
    
    # Rejestracja komend
    application.add_handler(CommandHandler("start", start))
    application.add_handler(CommandHandler("reset", start)) # reset robi to samo co start
    application.add_handler(CommandHandler("status", status))
    application.add_handler(CommandHandler("potwierdzam", potwierdzam))
    application.add_handler(CommandHandler("ignoruje", ignoruje))

    # Uruchomienie cyklicznego zadania
    job_queue = application.job_queue
    job_queue.run_repeating(perform_check, interval=CHECK_INTERVAL_SECONDS, first=10)

    # Wys³anie wiadomoœci o starcie
    bot = Bot(token=CONFIG.get('TelegramBot', 'bot_token'))
    asyncio.run(bot.send_message(
        chat_id=CONFIG.get('TelegramBot', 'chat_id'),
        text="?? Bot zosta³ pomyœlnie uruchomiony na serwerze! Wysy³am /start, aby wyœwietliæ instrukcjê."
    ))
    asyncio.run(start(Update(0, message=None), ContextTypes.DEFAULT_TYPE))


    # Uruchomienie bota
    application.run_polling()


if __name__ == '__main__':
    main()