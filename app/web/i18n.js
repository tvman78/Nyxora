window.I18N = {
  en: {},
  tr: {
    logs: "Günlük", presets: "Hazır ayarlar", workflow: "İş akışı", wf_vocals: "Vokal / Enstrüman",
    wf_speech: "Konuşma / Müzik", wf_stems: "Çoklu kanal", wf_tools: "Ses araçları", quality: "Kalite",
    m_fast: "Hızlı", m_balanced: "Dengeli", m_max: "Maksimum", effects: "Efektler ve temizlik",
    bass: "Bass güçlendirme", speed: "Hız (slowed ‹ 1 › hızlı)", keep_pitch: "Perdeyi koru",
    reverb: "Reverb miktarı", reverb_decay: "Reverb süresi (sn)", denoise: "Gürültü azaltma",
    dereverb: "Yankı / eko giderme", residual: "Altyapıdaki vokal kalıntılarını temizle",
    trim: "Baş/son sessizliği kırp", rmsil: "Uzun duraklamaları kısalt", normalize: "Normalizasyon", off: "Kapalı",
    export: "Dışa aktar", format: "Format", bits: "Bit derinliği", rate: "Örnekleme hızı", keep: "Orijinali koru",
    naming: "Dosya adı şablonu", outdir: "Çıktı klasörü", skip_empty: "Boş kanalları yazma",
    drop: "Ses dosyalarını buraya bırakın veya tıklayıp seçin", files: "Dosyalar", add_queue: "Kuyruğa ekle",
    ab: "A/B ön izleme", from: "Başlangıç", to: "bitiş", render: "Ön izleme oluştur", queue: "Kuyruk",
    pause: "Duraklat", resume: "Sürdür", clear: "Bitenleri temizle", copy: "Kopyala", save: "Dosyaya kaydet",
    original: "Orijinal", vocals: "Vokal", instrumental: "Altyapı", speech: "Konuşma", background: "Arka plan",
    drums: "Davul", other: "Diğer", guitar: "Gitar", piano: "Piyano", mix: "Miks",
    queued: "Sırada", running: "İşleniyor", done: "Bitti", failed: "Hata", cancelled: "İptal edildi",
    eta: "kalan", uploading: "Yükleniyor", no_files: "Önce bir dosya ekleyin", copied: "Panoya kopyalandı",
    saved_to: "Kaydedildi:", select_file: "Ön izleme için bir dosya seçin", rendering: "Ön izleme hazırlanıyor…",
    empty: "boş, yazılmadı", added: "kuyruğa eklendi", qp_missing: "Kalite Paketi yok", cpu: "CPU",
    qp_title: "Kalite Paketi", qp_text: "Stüdyo kalitesinde yapay zekâ ayrıştırma (BS/MelBand RoFormer, Demucs v4, MDX, yankı giderme). Ücretsiz, yaklaşık 3 GB, bir kez indirilir; modeller ilk kullanımda alınır.",
    qp_install: "Kur", qp_cancel: "İptal", qp_done: "Kalite Paketi kurulu", qp_for: "Kurulacak sürüm:", restart: "Yeniden başlat",
    update_ready: "Yeni sürüm hazır:", models: "yapay zekâ modeli",
  },
};
window.t = (key, fallback) => {
  const lang = localStorage.getItem("nyx-lang") || "en";
  return (window.I18N[lang] && window.I18N[lang][key]) || fallback || key;
};
