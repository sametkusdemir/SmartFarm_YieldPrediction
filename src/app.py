import streamlit as st
import config
from inference import YieldPredictor

st.set_page_config(page_title=config.PAGE_TITLE, page_icon=config.PAGE_ICON, layout="centered")


@st.cache_resource
def get_predictor():
    return YieldPredictor()


st.title(config.PAGE_TITLE)
st.markdown("FAO kaynaklı tarihi ülke düzeyinde verilerle eğitilmiş bir XGBoost prototipi.")
st.info("Bu uygulama tarla düzeyinde kesin bir tahmin ya da tarımsal girdi tavsiyesi vermez. "
        "Model, 1990–2013 dönemindeki ülke geneli verilerinin ilişkilerini kullanır.")

st.sidebar.header("Model girdileri")
selected_item = st.sidebar.selectbox("Ürün:", config.ITEMS)
selected_continent = st.sidebar.selectbox("Kıta:", config.CONTINENTS)
rain = st.sidebar.slider("Yıllık ortalama yağış (mm):", 51, 3240, 1083)
temp = st.sidebar.slider("Yıllık ortalama sıcaklık (°C):", 1.3, 30.65, 20.0, step=0.05)
pesticide = st.sidebar.number_input(
    "Ülke geneli yıllık pestisit kullanımı (ton):", min_value=0.04,
    max_value=367778.0, value=17529.44, step=1.0,
    help="Ülkenin toplam yıllık kullanımıdır; tarlaya uygulanacak doz değildir.",
)

if st.button("Verimi Hesapla 🚀", use_container_width=True):
    data = {
        "Item": selected_item,
        "Continent": selected_continent,
        "average_rain_fall_mm_per_year": rain,
        "avg_temp": temp,
        "pesticides_tonnes": pesticide,
    }
    try:
        result = get_predictor().predict(data)
        st.metric("Tahmini verim", f"{result / 100:,.2f} kg/da")
        st.caption(f"Model çıktısı: {result:,.2f} hg/ha (1 hg/ha = 0,01 kg/da)")
        st.caption("Tarihi veriye dayalı örnek model çıktısı; ürün ve bölge referansları ayrıca doğrulanmalıdır.")
    except Exception as exc:
        st.error(f"Tahmin oluşturulamadı: {exc}")

st.markdown("---")
st.caption("SmartFarm | v1.1 (önerilen düzeltme)")
