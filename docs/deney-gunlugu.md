# SmartFarm deney günlüğü

SmartFarm, 1990–2013 arasındaki ülke düzeyinde ürün verimini inceliyor. Veri setinde 101 ülke ve 10 ürün var. 28.242 satırdan 2.310 tam tekrar çıkarınca 25.932 satır kalıyor. [Kaggle veri seti](https://www.kaggle.com/datasets/patelris/crop-yield-prediction-dataset)

## 1. Uygulamayı ve ilk değerlendirmeyi doğruladık

Modelin beklediği pestisit sütununu ve sıcaklık kategorisini düzelttik. Tahmini hem hg/ha hem kg/da olarak gösterdik. Böylece arayüzün gönderdiği girdileri kaydedilmiş modelin beklediği biçimle eşleştirdik.

Rastgele testte 5.187 satırın 3.183’üyle aynı ülke, ürün ve yıl kombinasyonu eğitimde de vardı. Bu örtüşme nedeniyle 84,58 kg/da MAE sonucunu zaman ve ülke testleriyle tamamladık.

## 2. Ürün ve kıta medyanını karşılaştırdık

Geçmiş kayıtların ortanca verimini basit bir referans olarak seçtik. Her deneyde medyanı yalnızca eğitim verisinden hesapladık. Bir ürün ve kıta eşleşmesi yoksa ürünün eğitim medyanını, ürün de yoksa genel eğitim medyanını kullandık.

| Test | Medyan MAE (kg/da) | XGBoost MAE (kg/da) |
|---|---:|---:|
| Rastgele | 257,11 | 84,58 |
| 1990–2008 eğitim, 2009–2013 test | 310,29 | 147,96 |
| 21 ülkeyi dışarıda bırakma | 344,15 | 353,34 |

## 3. Ülke bazında beş test yaptık

Tek ülke testinin ülke seçimine ne kadar bağlı olduğunu görmek için `GroupKFold(n_splits=5)` kullandık. Grup anahtarı ülke adıdır (`Area`). Scikit-learn 1.7.2’nin varsayılan, karıştırmasız uygulaması daha çok kaydı olan ülkeleri önce yerleştirerek test gruplarının **satır sayılarını** dengeler. Ülkeleri elle seçmedik. Her ülkenin tüm kayıtları aynı grupta kaldı ve her ülke bir kez test edildi. Kıta, grupları oluştururken kullanılmadı. [Ülkelerin grup listesi](country_cv_membership.csv)

Her turda kalan dört grupta XGBoost’u aynı ayarlarla yeniden eğittik ve medyanları aynı eğitim satırlarından hesapladık. MAE, tahminin gerçek verimden ortalama kaç kg/da saptığını gösterir.

| Grup | Ülke | Satır | Medyan MAE | XGBoost MAE |
|---|---:|---:|---:|---:|
| 1 | 16 | 5.197 | 276,85 | 440,29 |
| 2 | 21 | 5.193 | 296,52 | 326,84 |
| 3 | 21 | 5.175 | 401,87 | 324,11 |
| 4 | 21 | 5.171 | 355,11 | 346,20 |
| 5 | 22 | 5.196 | 355,59 | 356,43 |
| Tüm test satırları | 101 | 25.932 | **337,12** | 358,82 |

Medyan beş grubun üçünde daha düşük hata verdi. Her ülkeye eşit ağırlık verdiğimizde fark daraldı. Medyan 353,46 kg/da, XGBoost 357,23 kg/da hata verdi. Sonuçlar tarihsel ülke düzeyi verilerini kapsar. [Grup metrikleri](country_cv_scores.csv)

## Deneyi yeniden çalıştırma

Python ortamını README’deki kurulum adımlarıyla hazırlayın ve Kaggle’dan indirdiğiniz `yield_df.csv` dosyasını `data/` dizinine koyun.

```bash
python scripts/review_validation.py data/yield_df.csv
python scripts/review_validation.py data/yield_df.csv --country-folds docs
python -m unittest discover -s tests -v
```
