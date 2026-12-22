# Akıllı Ofis Enerji Planlama ve Tüketim Tahmin Sistemi

**Teslim eden:** Mehmet Ali Güzel  
**Tarih:** Aralık 2026

**Analitik çalışma | Günlük enerji öngörüsü ve operasyonel risk incelemesi**

## 1. Yönetici özeti

UCI Appliances Energy Prediction verisindeki 19.735 ölçümden 136 tam günlük tüketim kaydı elde edildi. Geçmiş yedi günlük pencere sonrasında 129 model satırı kaldı. Ertesi gün için iki naive yaklaşım, ElasticNet ve histogram tabanlı gradyan artırma (HGB) karşılaştırıldı. Doğrulamada haftalık naive en düşük birleşik hata skorunu (0,7433) verirken en iyi ML adayı HGB (0,7548) oldu. Önceden seçilmiş iki yaklaşımın final testinde HGB'nin MAE değeri 3,33 kWh, haftalık naive'ın 3,76 kWh oldu. HGB RMSE'yi %24,32 azalttı fakat üç yüksek tüketimli günün tamamını düşük öngördü. Bu nedenle haftalık naive operasyonel referans olarak korunmalı, HGB ise paralel pilot olarak izlenmelidir.

## 2. İş problemi, kullanıcı ve karar bağlamı

Tesis yöneticisi bir sonraki günün cihaz enerjisini önden bilmek ister. Tahmin gün sonu, t gününe ait ölçümler henüz alınmadan t-1 günü tamamlandıktan sonra üretilir. Amaç bütçeleme ve hazırlık için karar desteğidir; otomatik cihaz kontrolü ve mali karar kapsam dışıdır. Veri gerçek bir düşük enerjili konuta aittir; ofis senaryosu bir uygulama çerçevesidir. Sonuç başka binalara doğrudan genellenemez. Hedef yalnızca Appliances ölçümlerinin toplamıdır; tüm bina elektriği veya klima tüketimi değildir.

## 3. Veri kaynağı, lisans, zaman aralığı ve veri sözleşmesi

- Kaynak: Candanedo, L. (2017). *Appliances Energy Prediction* [Dataset]. UCI Machine Learning Repository. DOI: [10.24432/C5VC8G](https://doi.org/10.24432/C5VC8G).
- [Resmî veri sayfası](https://archive.ics.uci.edu/dataset/374/appliancesenergyprediction), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- İndirme: 20 Aralık 2026; resmî [ZIP](https://archive.ics.uci.edu/static/public/374/appliances+energy+prediction.zip), dosya: `energydata_complete.csv`.
- Ham zaman aralığı: 11.01.2016 17:00 – 27.05.2016 18:00; ardışık aralıklar 10 dakika. Zaman damgaları kaynaktaki yerel gösterimle kullanıldı, zaman dilimi dönüşümü yapılmadı.
- Sözleşme: benzersiz tarih damgası, 10 dakikalık hizalama, gün başına 144 örnek, negatif olmayan Wh, %0–100 bağıl nem, geçerli sıcaklıklar ve gerekli alanların eksiksizliği.

### Ham veri sözlüğü

| Alan | Anlam | Birim |
|---|---|---|
| date | Ölçüm zamanı | tarih-saat |
| Appliances | Cihaz enerjisi (hedef) | Wh/10 dk |
| lights | Aydınlatma enerjisi | Wh/10 dk |
| T1–T9 | Bölge sıcaklıkları; T4 ofis odası | °C |
| RH_1–RH_9 | Bölge bağıl nemleri | % |
| T_out | Yakın hava istasyonu sıcaklığı | °C |
| RH_out | Dış hava bağıl nemi | % |
| Windspeed | Hava istasyonu rüzgâr hızı | m/s |
| Press_mm_hg | Basınç (modelde kullanılmadı) | mmHg |
| Visibility | Görüş mesafesi (kullanılmadı) | km |
| Tdewpoint | Çiy noktası (kullanılmadı) | °C |
| rv1, rv2 | Rastgele kontrol değişkenleri (kullanılmadı) | boyutsuz |

T6 bina dışı sensördür; T4 iç ortam vekili olarak seçildi. Ham dosyada olmayan çalışan sayısı, doluluk veya cihaz çalışma süresi eklenmedi.

## 4. Veri kalite raporu

Ham tablo 19.735 satır ve 29 kolondur. Tarih pandas datetime, enerji alanları tamsayı, çevresel ölçümler ondalıklı sayıdır; ayrıntılı gerçek tip, minimum, maksimum ve eksik değer sayıları [kolon profilinde](tables/01_column_profile.csv) listelenir. Tarih tekrarı 0; eksik hücre 0; tarih hizası 10 dakikadır. Alan ve gün bazlı eksiklik dökümü [ayrı tabloda](tables/02_missing_by_day.csv) yer alır.

| Kontrol | Sonuç |
|---|---|
| Negatif Appliances/lights | 0 |
| %0–100 dışında nem | 0 |
| -30–50 °C tarama aralığı dışında sıcaklık | 0 |
| Appliances aralığı | 10–1080 Wh |
| lights aralığı | 0–70 Wh |
| T4 sıcaklığı | 15,10–26,20 °C |
| T_out sıcaklığı | -5,00–26,10 °C |
| RH_4 | %27,66–51,09 |
| RH_out | %24–100 |

Sıcaklık taraması mühendislik amaçlı kaba bir kontrol olup kalibrasyon testi değildir. Aşırı enerji değerleri otomatik olarak hatalı sayılmadı; aykırı günler korundu.

![Kapsama](figures/05_coverage.png)

**Bulgu ve operasyonel anlam:** İlk ve son gün tamamlanmamış; ara günler tamdır. Eksik günleri sıfırla doldurmak yapay düşük tüketim yaratır. Kapsama %100 değilse günlük tahmin girdileri yayınlanmamalıdır. [Kapsama tablosu](tables/03_coverage.csv).

## 5. Günlük toplulaştırma ve birim dönüşümü

Her takvim günü için 10 dakikalık enerji kayıtları toplanıp 1000'e bölündü:

`daily_energy_kwh(t) = sum(Appliances_i, i ∈ t) / 1000`.

Örneğin 144 ölçümün toplamı 13.000 Wh ise günlük tüketim 13 kWh'dir. Wh zaten enerji olduğundan yeniden 10 dakika ile çarpılmadı.

| Gün | Ölçüm | Kapsama | Ham kısmi toplam |
|---|---:|---:|---:|
| 11.01.2016 | 42 | %29,17 | 5,74 kWh |
| 27.05.2016 | 109 | %75,69 | 14,86 kWh |

Bu iki gün çıkarıldığında 138 yerine 136 tam gün (12.01–26.05) kalır. Kısmi toplamlar tam günle kıyaslanamaz; eksik günler tahmin matrisi için NaN tutuldu. Günlük çıktı [daily.csv](data/processed/daily.csv). Yedi günlük geçmiş oluşması için ilk 7 tam gün modellemeye katılmadı; 129 satır kullanıldı.

## 6. Keşifsel analiz ve iş bulguları

![Günlük seri](figures/01_daily_series.png)

**Bulgu:** Günlük tüketim dalgalıdır; Nisan başında 27,15 kWh ile tepe görülür. Aylık ortalamalar Ocak 13,89, Şubat 14,54, Mart 13,96, Nisan 14,24, Mayıs 13,39 kWh. **Operasyonel anlam:** Yalnızca aylık ortalamaya göre hazırlık yapmak tepe günlerini yeterince açıklamaz.

![Dağılım](figures/02_distribution.png)

**Bulgu:** Ortalama 14,03, medyan 13,25, standart sapma 4,37 kWh; min 5,40, Q1 10,82, Q3 16,08, max 27,15 kWh. IQR yöntemi (1,5 × IQR) 25 Mart (25,98), 4 Nisan (27,15), 22 Nisan (24,57) ve 13 Mayıs (24,28) günlerini işaretler. Bunlar fiziksel olarak geçersiz değerler değildir. **Operasyonel anlam:** Pikler maliyet ve kapasite planlaması için önemli olduğu için korunmalıdır.

![Sıcaklık](figures/03_weather.png)

**Bulgu:** Aynı gün dış sıcaklık ortalaması ile tüketim korelasyonu -0,010, yaklaşık sıfırdır. **Operasyonel anlam:** Tek başına sıcaklıkla bütçe ayarlamak desteklenmiyor; gecikmeli birleşik etkiler modelde sınanabilir.

![Haftanın günleri](figures/04_weekdays.png)

**Bulgu:** Hafta içi 13,85; hafta sonu 14,48 kWh. Pazartesi ortalaması 15,99, cumartesi 15,30, salı 12,55 kWh. **Operasyonel anlam:** Veri konut ölçümü olduğundan tipik ticari ofis hafta sonu düşüşü varsayılamaz.

![Aydınlatma](figures/06_lights.png)

**Bulgu:** Aynı gün aydınlatma ve cihaz enerjisi korelasyonu 0,285 ile zayıf-orta pozitiftir. **Operasyonel anlam:** Aydınlatma bir faaliyet vekili olabilir, ancak ertesi gün için yalnızca geçmiş ölçümü kullanılır.

Tam seri üzerindeki betimleyici korelasyonlar lag_1 için 0,076, lag_7 için 0,125'tir. Geçmiş tüketim sinyali zayıftır; doğrulama karşılaştırması tahmin için daha güvenilir ölçüdür. EDA sonuçları betimleyicidir, nedensellik kanıtı değildir; seçim skoru ve ayarları yalnızca eğitim/doğrulama kullanır.

## 7. Özellik mühendisliği

t hedef günü, t-1 son tamamlanmış gündür. Önce tam takvim oluşturuldu; eksik günler satır kaydırılarak atlanmadı. Her ölçüm temelli özellik yalnızca geçmişte tamamlanmış ölçümlerden oluşturuldu.

| Özellik | Kaynak ve formül | Birim | t öncesi hazır mı? |
|---|---|---|---|
| weekday_sin | sin(2π × haftanın günü / 7) | boyutsuz | Evet |
| weekday_cos | cos(2π × haftanın günü / 7) | boyutsuz | Evet |
| weekend | gün 5 veya 6 ise 1 | 0/1 | Evet |
| month | t tarihinin ayı | 1–12 | Evet |
| lag_1, lag_7 | hedef(t-1), hedef(t-7) | kWh | Evet |
| mean_3 | t-3…t-1 ortalaması | kWh | Evet |
| mean_7 | t-7…t-1 ortalaması | kWh | Evet |
| std_7 | t-7…t-1 örnek standart sapması | kWh | Evet |
| max_7 | t-7…t-1 maksimumu | kWh | Evet |
| outdoor_mean_prev | t-1 T_out ortalama | °C | Evet |
| outdoor_min_prev | t-1 T_out min | °C | Evet |
| outdoor_max_prev | t-1 T_out max | °C | Evet |
| outdoor_range_prev | t-1 Tmax – Tmin | °C | Evet |
| humidity_mean_prev | t-1 RH_out ortalama | % | Evet |
| humidity_std_prev | t-1 RH_out örnek std | yüzde puan | Evet |
| office_outdoor_gap_prev | t-1 ort(T4) – ort(T_out) | °C | Evet |
| lights_kwh_prev | t-1 sum(lights)/1000 | kWh | Evet |
| heating_gap_prev | max(0, 18 – t-1 ort(T_out)) | °C | Evet |
| wind_mean_prev | t-1 Windspeed ortalaması | m/s | Evet |

18 °C referansı ısıtma ihtiyacını yaklaşık temsil eden fiziksel bir vekildir; gerçek termostat değeri veya HVAC tüketimi değildir. Tatil göstergesi bina kullanımına ait doğrulanmış takvim olmadığından kullanılmadı. Haftanın günü sinüs/kosinüs ile kodlanarak pazar ve pazartesi yakınlığı korunur. Temel set 10 takvim/geçmiş, tam set 20 özellik içerir.

Leakage kontrolü: rolling hesapları yalnızca `shift(1)` sonrasından, lag_7 yalnızca yedi gün önceden alınır. Hava ve ışık dâhil tüm ölçüm özellikleri `shift(1)` ile gecikmiştir. Kodda eşitlik assertion'ları ve kronolojik ayrım kontrolü vardır. `shift(-1)` yoktur. Model matrisi [CSV](data/processed/model_matrix.csv).

## 8. Zaman bazlı doğrulama tasarımı

| Bölüm | Tarihler | Gün | Oran |
|---|---|---:|---:|
| Eğitim | 19.01–16.04.2016 | 89 | %69,0 |
| Doğrulama | 17.04–06.05.2016 | 20 | %15,5 |
| Final test | 07.05–26.05.2016 | 20 | %15,5 |

Rastgele bölme yapılmadı. Her tarih için geçmiş gerçek değerler gün sonunda artık biliniyor kabul edilir; bu bir günlük rolling-origin tahmin protokolüdür, 20 günlük tek seferde tahmin değildir. Ölçekleme ElasticNet Pipeline içinde eğitimde fit edilir. HGB ölçekleme gerektirmez. Eksikler doldurulmadığı için imputation yoktur. Yüksek/düşük eşikleri eğitim hedefinin Q3/Q1 değerleri: ≥16,48 ve ≤11,20 kWh; test görülmeden sabitlenmiştir. Seçim ardından ML eğitim+doğrulama ile yeniden fit edildi. Test ayar veya eşik kararında kullanılmadı.

## 9. Baseline ve model karşılaştırması

Naive lag_1 ve lag_7 basit, hızlı ve yorumlanabilir. ElasticNet L1/L2 düzenleme ile katsayıları sınırlar; HGB doğrusal olmayan ilişkileri yakalar. Küçük veri nedeniyle 3 ElasticNet ayarı (alpha 0,1/0,5/1; l1_ratio 0,3/0,5/0,5) ve 2 HGB ayarı (yaprak 5/9, min_samples_leaf 12/16; learning_rate 0,05, max_iter 100) her iki özellik setinde değerlendirildi. HGB'nin yaprak sınırı aşırı öğrenme riskini düşürmeyi amaçlar.

Seçim skoru = (MAE/lag_1 MAE + RMSE/lag_1 RMSE + yüksek tüketim MAE/lag_1 yüksek MAE)/3; düşük iyidir. MAE günlük planı, RMSE büyük hataları, yüksek gün MAE pik riskini temsil eder. WAPE ayrıca raporlanır.

| Deney | MAE | RMSE | Yüksek MAE | Skor |
|---|---:|---:|---:|---:|
| lag_7 | 2,680 | 3,458 | 5,375 | 0,7433 |
| HGB tam 2 | 2,808 | 3,354 | 5,519 | 0,7548 |
| HGB temel 2 | 2,791 | 3,377 | 6,495 | 0,7915 |
| HGB tam 1 | 3,053 | 3,571 | 5,868 | 0,8101 |
| HGB temel 1 | 3,023 | 3,611 | 6,142 | 0,8201 |
| ElasticNet tam 1 | 3,178 | 3,936 | 6,654 | 0,8799 |
| ElasticNet temel 1 | 3,209 | 3,886 | 6,812 | 0,8855 |
| ElasticNet temel 3 | 2,980 | 3,771 | 8,446 | 0,9143 |
| ElasticNet tam 3 | 2,980 | 3,771 | 8,446 | 0,9143 |
| ElasticNet tam 2 | 3,176 | 3,926 | 8,086 | 0,9330 |
| ElasticNet temel 2 | 3,182 | 3,935 | 8,098 | 0,9350 |
| lag_1 | 3,121 | 4,536 | 8,830 | 1,0000 |

Tüm deneylerin hiperparametreleri, süreleri (saniye), özellik seti, WAPE ve hata yönü [deney tablosundadır](tables/05_validation_experiments.csv); süreler donanıma bağlıdır. Naive için fit yoktur.

Hava+ışık grubu HGB ayar 2’de yüksek-gün MAE'yi 6,49'dan 5,52'ye iyileştirmiştir; genel MAE hafif yükselirken RMSE azalmıştır. ElasticNet ayar 1'de tam setin MAE'si 3,21'den 3,18'e düşse de RMSE artmıştır. Bu nedenle katkı koşullu ve sınırlıdır; ayrı ayrı hava ve ışığın nedensel etkisi ölçülmemiştir.

Doğrulama skoru, sadelik ve düşük maliyet nedeniyle haftalık naive referans seçimidir. ML içinde HGB tam ayar 2 seçildi; daha yüksek açıklanabilirlik için permütasyon analizi yapılır. Finalde bu iki aday karşılaştırılır; test sonucu doğrulama seçimini geriye dönük değiştirmez.

## 10. Final test sonuçları

| Ölçüt | Haftalık naive | HGB |
|---|---:|---:|
| MAE (kWh) | 3,764 | 3,334 |
| RMSE (kWh) | 5,660 | 4,283 |
| WAPE (%) | 27,51 | 24,37 |
| Ortalama hata (tahmin-gerçek, kWh) | -0,643 | +0,421 |
| MAE iyileşmesi (%) | 0 | 11,43 |
| RMSE iyileşmesi (%) | 0 | 24,32 |
| WAPE iyileşmesi (%) | 0 | 11,43 |

MAE = ortalama mutlak hata; RMSE = kare ortalamanın kökü; WAPE = 100 × toplam mutlak hata / toplam gerçek tüketim. İyileşme = 100 × (baseline hata − model hata)/baseline hata. Pozitif değer iyileşmedir. WAPE tek tek sıfıra yakın hedeflere bölmez; toplam gerçek sıfır olursa hesaplanamaz. Bu testte tüm hedefler pozitiftir.

![Tahmin-seri](figures/07_actual_prediction.png)

**Bulgu:** HGB dalgalanmaları naive'a göre daha ılımlı izler; en yüksek günleri kaçırır. **Operasyonel anlam:** Genel hata azalsa da pik kontrolü gerekir.

![Gerçek-tahmin](figures/10_actual_scatter.png)

**Bulgu:** Büyük gerçek tüketimler köşegenin altında kalır. **Operasyonel anlam:** yüksek tüketimlerde ek hazırlık ihtiyacı vardır.

## 11. Hata analizi ve vaka incelemeleri

![Zaman içi hata](figures/08_error_time.png)

**Bulgu:** Mayıs 13 ve 26 gibi günlerde büyük negatif hatalar, Mayıs 20 ve 10'da pozitif hatalar görülür. **Operasyonel anlam:** hata yönü tüketim seviyesine bağlıdır.

![Hata dağılımı](figures/09_error_distribution.png)

**Bulgu:** Ortalama hata +0,42 kWh olsa da negatif uç geniştir. **Operasyonel anlam:** Ortalama bias tek başına risk göstergesi olamaz.

| Tarih | Gerçek | HGB | Hata (kWh) |
|---|---:|---:|---:|
| 13.05 | 24,28 | 15,15 | -9,13 |
| 26.05 | 21,17 | 12,55 | -8,62 |
| 20.05 | 9,32 | 16,30 | +6,98 |
| 10.05 | 9,50 | 15,48 | +5,98 |
| 21.05 | 23,28 | 17,40 | -5,88 |

| Grup | Gün | Naive MAE | HGB MAE | HGB bias |
|---|---:|---:|---:|---:|
| Yüksek | 3 | 9,93 | 7,88 | -7,88 |
| Orta | 10 | 2,30 | 1,66 | +0,56 |
| Düşük | 7 | 3,21 | 3,78 | +3,78 |

Üç yüksek günün tamamında düşük, yedi düşük günün tamamında yüksek tahmin görülür. Bu ortalamaya çekilme davranışı, özellikle yüksek günlerde planlama açısından sakıncalıdır. Grup sayısı küçük olduğu için güvenilir genelleme yapılamaz.

Dört farklı gün vaka incelemesi (iki uç rol çifti aynı tarihlere denk geldiği için ek iki gün seçilmiştir):

- **13 Mayıs:** En yüksek gerçek ve en büyük negatif hata. Önceki gün 10,40, geçen hafta 14,51 ve son 7 gün ortalaması 11,60 kWh; ani artış geçmişte belirgin değildir. Ek faaliyet kontrolü gerekli.
- **20 Mayıs:** En düşük gerçek ve en büyük pozitif hata. lag_7 24,28, lag_1 10,08 kWh; çelişkili geçmiş sinyali aşırı tahmine katkı sağlamış olabilir. Geçen haftanın pikinin tekrarlanmayabileceği yöneticiye bildirilmelidir.
- **26 Mayıs:** 21,17 kWh gerçek değer, 12,55 tahmin. lag_7 10,08, lag_1 12,08 kWh. Düşük yakın dönem sinyalleri ani yüksek talebi öngörememiş olabilir.
- **10 Mayıs:** 9,50 kWh gerçek, 15,48 tahmin. lag_1 12,25, ışık t-1 0,95 kWh, dış sıcaklık t-1 18,52 °C. Faaliyet vekilinin ertesi gün tüketimiyle birebir örtüşmediği bir örnektir.

Bu yorumlar olası açıklamalardır, tek-gün nedensel katkı veya donanım arızası tespiti değildir. [Vaka verisi](tables/10_cases.csv), [en kötü beş hata](tables/08_top5_errors.csv).

## 12. Özellik etkisi ve model yorumu

![Özellik önemleri](figures/11_importance.png)

**Bulgu:** Eğitimde fit edilmiş seçilen HGB'nin doğrulama dönemindeki 40 tekrarlı permütasyon analizinde lag_7'nin karıştırılması MAE'yi ortalama 0,58 kWh, geçmiş rüzgâr 0,26, std_7 0,25 ve dış min sıcaklık 0,13 artırdı. **Operasyonel anlam:** Geçmiş hafta ve değişkenlik izlenmeli. Önemi düşük veya negatif değişkenler bu örneklemde ek fayda sağlamamış olabilir. Önem değerleri yön/etki katsayısı veya nedensellik değildir; ilişkili alanlar birbirinin bilgisini taşıyabilir. [Önem tablosu](tables/11_importance.csv). Haftalık naive'ın tek etkili girdisi lag_7'dir.

## 13. Operasyonel öneri ve sınırlılıklar

**Tesis yöneticisine özet:**

- Tahmini ertesi günün Appliances kWh toplamı olarak okuyun; tüm bina yükü değildir. Haftalık naive referansını ve HGB pilotunu birlikte izleyin.
- HGB test MAE'si 3,33 kWh: örneğin 15 kWh tahminin tipik mutlak sapması bu büyüklüktedir; garanti aralığı değildir. Test RMSE 4,28 kWh, yüksek gün MAE 7,88 kWh'dir.
- Tahmin eğitim Q3'ü 16,48 kWh seviyesine eriştiğinde, modeller ayrıştığında veya son yedi gün değişkenliği yükseldiğinde tesis faaliyet takvimi, aydınlatma ve varsa ekipman kayıtlarını insan incelesin. Bir modelin düşük değeri yüksek tüketim olmayacağını garanti etmez.
- Geçerli tarih, 144 benzersiz ölçüm, tam geçmiş 7 gün, fiziksel aralık, gün sonu kapanışı ve güncel ortam verisi yoksa tahmin yayımlanmasın; eksiklerle ilgili uyarı verilsin.
- Her hafta gerçek/tahmin karşılaştırması; her ay yeniden değerlendirme; mevsim, sensör veya kullanım düzeni değişiminde ek kontrol. İlk yeni saha verisiyle eşiklerin ve hata toleransının yeniden belirlenmesi gerekir.
- Kabul edilebilir hata, bina yöneticisinin toleransı ve kapasite planıyla belirlenmelidir. Mevcut veri bu sınırı sağlamıyor olabilir; yüksek günlerde 7,88 kWh sapma sebebiyle otomatik karar uygun değildir.
- 4,5 aylık tek konut, kısa test, gerçek gelecek hava tahmini ve doluluk verisi olmaması kısıtlardır. Sistem kontrol komutu veya otomatik mali karar üretmez.

## 14. Sonuç ve sonraki adımlar

136 tam gün, sızıntısız 129 örnek, 12 doğrulama deneyi ve 20 günlük holdout ile proje tamamlandı. Haftalık naive doğrulama referansını korurken HGB finalde daha düşük genel hata verdi; bu sonuç henüz üretim kararı değildir. Yeni veride ileriye dönük pilot, hava tahmininin ayrı ve zaman damgalı olarak eklenmesi, mevsimsel doğrulama ve yüksek tüketim hatalarının izlenmesi önerilir.

### Yeniden üretim

Python 3.12; pandas 2.2.3, NumPy 2.3.5, scikit-learn 1.8.0, matplotlib 3.10.8.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python analiz.py
```

Kod ham CSV'den tabloları ve grafikleri yeniden oluşturur. Random seed 42, kronolojik ayrımlar sabittir. Grafikler ve tablo sonuçları teslimde hazırdır; yeniden çalıştırma süreleri değişebilir. Veri kaynağı ve klasör düzeni README'de yer alır.

### Son değerlendirme sorusu: İnsan onaylı agent geçiş planı

1. **Veri izleme:** Agent günlük sensör, sayaç ve zaman damgalarını toplar; kapsama, tekrar, fiziksel sınır ve gecikme kontrolü yapar. İlk aşamada CSV, sonra salt okunur sayaç API'si ve veri tabanı; ekipman takvimi yalnızca doğrulanmış ek veri olarak kullanılır.
2. **Tahmin ve anomali:** Mevcut model sürümlü tahmin aracı olur; agent kendi kendine ağırlıkları değiştirmez. Naive ve HGB sonuçları karşılaştırılır, anomali olarak gerçekleşen tüketim ve tahmin farkı eğitim/doğrulamada belirlenen eşiklerle incelenir.
3. **Öneri ve insan onayı:** Agent tahmin, hata bandının sınırları, veri kalite bayrağı ve gerekçeli kontrol listesi sunar. Klima ayarı, ekipman açma/kapama ve mali kararlar tesis yöneticisinde kalır. Onay ve gerekçe kayıt altına alınır.
4. **İzleme ve güvenlik:** Kapsama, şema, veri dağılımı, MAE/RMSE/WAPE, bias ve yüksek gün hataları haftalık izlenir. Model sürümü, veri sürümü, tarih ve öneri geçmişi tutulur. Yetkiler salt okunur, onay akışı kapalı varsayılanlıdır. Tahminler kesin bilgi olarak sunulmaz.
5. **Öneri üretmeme:** Veri eksik/tekrarlı, geç gelen, dağılımı belirgin değişmiş veya sahada doğrulanmamışsa; modeller ciddi ayrışıyorsa ya da hata seviyesi önceden tanımlanan toleransı aşıyorsa öneri yerine inceleme uyarısı üretir.
6. **Geçiş:** Önce mevcut CSV ile çevrimdışı prototip; ardından canlı veriyi yalnızca izleyen shadow pilot; sonra insan onaylı günlük rapor; performans ve kalite koşulları sağlanırsa sürümlü üretim. Üretimde geri alma ve durdurma mekanizması korunur; kritik kararlar hiçbir aşamada otomatik verilmez.
