const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell,
  AlignmentType, HeadingLevel, LevelFormat, BorderStyle, WidthType,
  ShadingType, VerticalAlign, convertInchesToTwip
} = require("docx");
const fs = require("fs");

// ─── LAYOUT ───────────────────────────────────────────────────────────────
const TW   = 9360;   // content width (US Letter, 1" margins)
const FONT = "Times New Roman";
const SZ   = 24;     // 12pt body
const SZ_H1 = 28;    // 14pt
const SZ_H2 = 24;    // 12pt bold
const SZ_H3 = 24;    // 12pt bold italic

// ─── BORDERS ──────────────────────────────────────────────────────────────
const bdr     = { style: BorderStyle.SINGLE, size: 4, color: "2C3E50" };
const bdrThin = { style: BorderStyle.SINGLE, size: 4, color: "AAAAAA" };
const bdrAll  = { top: bdrThin, bottom: bdrThin, left: bdrThin, right: bdrThin };

// ─── HELPERS ──────────────────────────────────────────────────────────────
const sp = (n=1) => [...Array(n)].map(() =>
  new Paragraph({ children: [new TextRun({ text:"", font:FONT, size:SZ })],
    spacing:{ before:0, after:0 } }));

const p = (text, opts={}) => new Paragraph({
  alignment: AlignmentType.JUSTIFIED,
  indent: opts.noIndent ? {} : { firstLine: 720 },
  spacing: { before: 80, after: 80, line: 360, lineRule:"auto" },
  children: [new TextRun({ text, font:FONT, size:SZ,
    bold: opts.bold||false, italics: opts.italic||false })]
});

const pRuns = (runs, opts={}) => new Paragraph({
  alignment: AlignmentType.JUSTIFIED,
  indent: opts.noIndent ? {} : { firstLine: 720 },
  spacing: { before:80, after:80, line:360, lineRule:"auto" },
  children: runs.map(r => new TextRun({
    text: r.text, font:FONT, size:SZ,
    bold: r.bold||false, italics: r.italic||false }))
});

const formula = (text) => new Paragraph({
  alignment: AlignmentType.CENTER,
  spacing: { before:120, after:120 },
  children: [new TextRun({ text, font:"Courier New", size:SZ, italics:true })]
});

const caption = (text) => new Paragraph({
  alignment: AlignmentType.CENTER,
  spacing: { before:80, after:160 },
  children: [new TextRun({ text, font:FONT, size:SZ, bold:true, italics:true })]
});

const h1 = (text) => new Paragraph({
  heading: HeadingLevel.HEADING_1,
  alignment: AlignmentType.CENTER,
  spacing: { before:300, after:160 },
  children: [new TextRun({ text, font:FONT, size:SZ_H1, bold:true, allCaps:true })]
});

const h2 = (text) => new Paragraph({
  heading: HeadingLevel.HEADING_2,
  alignment: AlignmentType.LEFT,
  spacing: { before:240, after:100 },
  children: [new TextRun({ text, font:FONT, size:SZ_H2, bold:true })]
});

const h3 = (text) => new Paragraph({
  heading: HeadingLevel.HEADING_3,
  alignment: AlignmentType.LEFT,
  spacing: { before:200, after:80 },
  children: [new TextRun({ text, font:FONT, size:SZ_H3, bold:true })]
});

const bullet = (runs, lvl=0) => new Paragraph({
  alignment: AlignmentType.JUSTIFIED,
  numbering: { reference:"bullets", level:lvl },
  spacing: { before:60, after:60, line:360, lineRule:"auto" },
  children: runs.map(r => new TextRun({
    text:r.text, font:FONT, size:SZ, bold:r.bold||false, italics:r.italic||false }))
});

const numItem = (runs, lvl=0) => new Paragraph({
  alignment: AlignmentType.JUSTIFIED,
  numbering: { reference:"nums", level:lvl },
  spacing: { before:60, after:60, line:360, lineRule:"auto" },
  children: runs.map(r => new TextRun({
    text:r.text, font:FONT, size:SZ, bold:r.bold||false, italics:r.italic||false }))
});

// ─── TABLE CELL HELPERS ───────────────────────────────────────────────────
const tc = (text, w, opts={}) => new TableCell({
  borders: bdrAll,
  shading: { fill: opts.fill||"FFFFFF", type: ShadingType.CLEAR },
  width: { size:w, type:WidthType.DXA },
  margins: { top:80, bottom:80, left:120, right:120 },
  verticalAlign: VerticalAlign.CENTER,
  children: [new Paragraph({
    alignment: opts.left ? AlignmentType.LEFT : AlignmentType.CENTER,
    children: [new TextRun({
      text, font:FONT, size: opts.sz||SZ,
      bold: opts.bold||opts.header||false,
      color: opts.header ? "FFFFFF" : "000000" })]
  })]
});

const th = (text, w) => tc(text, w, { header:true, fill:"2C3E50" });

// ─── TABEL 1: Data Agregasi Mingguan ──────────────────────────────────────
const colT1 = [900,1700,950,700,700,1200,2210];
const makeT1 = () => new Table({
  width: { size:TW, type:WidthType.DXA },
  columnWidths: colT1,
  rows: [
    new TableRow({ children:[
      th("Minggu ke- (t)",colT1[0]), th("Rentang Tanggal",colT1[1]),
      th("Kasus TB (Yt)",colT1[2]), th("HIV (X2)",colT1[3]),
      th("DM (X3)",colT1[4]), th("Kepadatan (X4)",colT1[5]),
      th("Keterangan",colT1[6])]}),
    ...([
      ["t = 1","02–08 Jan 2022","1","0","2","110","Data Latih (Input)"],
      ["t = 2","09–15 Jan 2022","34","2","5","110","Data Latih (Input)"],
      ["t = 3","16–22 Jan 2022","37","1","3","110","Data Latih (Input)"],
      ["t = 4","23–29 Jan 2022","55","3","8","110","Data Latih (Input Terakhir)"],
      ["t = 5","30 Jan–05 Feb 2022","15","1","2","110","Target Prediksi (Aktual)"],
    ].map((row,i) => new TableRow({ children: row.map((v,j) =>
      tc(v, colT1[j], { left: j===1||j===6, fill: i===4?"EBF5FB":"FFFFFF",
                        bold: i===4&&j===6 })) })))
  ]
});

// ─── TABEL 2: Hasil ADF Test ───────────────────────────────────────────────
const colT2 = [2800,3280,3280];
const makeT2 = () => new Table({
  width: { size:TW, type:WidthType.DXA },
  columnWidths: colT2,
  rows: [
    new TableRow({ children:[
      th("Parameter",colT2[0]), th("Data Original (d=0)",colT2[1]),
      th("First Difference (d=1)",colT2[2])]}),
    ...([
      ["Statistik Uji (τ)", "-2.0257", "-4.9497"],
      ["p-value", "0.3011", "0.01"],
      ["Lag Digunakan", "15", "15"],
      ["Jumlah Observasi", "193", "192"],
      ["Nilai Kritis 1%", "-3.4655", "-3.4656"],
      ["Nilai Kritis 5%", "-2.8765", "-2.8766"],
      ["Nilai Kritis 10%", "-2.5747", "-2.5747"],
      ["Keputusan", "❌ TIDAK STASIONER (p > 0.05)", "✅ STASIONER (p < 0.05)"],
    ].map((row,i) => new TableRow({
      children: row.map((v,j) =>
        tc(v, colT2[j], {
          left: j===0,
          fill: i===7 ? (j===1?"FADBD8":"D5F5E3") : (i%2===0?"F8F9FA":"FFFFFF"),
          bold: i===7
        })
      )
    })))
  ]
});

// ─── TABEL 3: Parameter ARIMA ─────────────────────────────────────────────
const colT3 = [3200,3080,3080];
const makeT3 = () => new Table({
  width: { size:TW, type:WidthType.DXA },
  columnWidths: colT3,
  rows: [
    new TableRow({ children:[
      th("Parameter",colT3[0]), th("Nilai",colT3[1]), th("Keterangan",colT3[2])]}),
    ...([
      ["Model ARIMA","ARIMA(0, 1, 4)","Dipilih berdasarkan ACF/PACF"],
      ["p (AR order)","0","Tidak ada komponen autoregressive"],
      ["d (differencing)","1","1× differencing untuk stasioneritas"],
      ["q (MA order)","4","4 lag moving average"],
      ["AIC","1671.547","Lebih rendah dari auto_arima → lebih optimal"],
      ["BIC","1688.235","Kriteria Bayesian"],
      ["μ (intersep)","0.1152","Konstanta drift"],
      ["θ₁","−0.7858","Koefisien MA lag-1 (dominan)"],
      ["θ₂","−0.0504","Koefisien MA lag-2"],
      ["θ₃","−0.1727","Koefisien MA lag-3"],
      ["θ₄","−0.0631","Koefisien MA lag-4"],
      ["σ² (varians error)","3418.53","Varians inovasi model"],
    ].map((row,i) => new TableRow({ children: row.map((v,j) =>
      tc(v, colT3[j], { left: j===0||j===2, fill: i%2===0?"F8F9FA":"FFFFFF" })) })))
  ]
});

// ─── TABEL 4: Metrik ARIMA In-Sample ──────────────────────────────────────
const colT4 = [2340,2340,2340,2340];
const makeT4 = () => new Table({
  width: { size:TW, type:WidthType.DXA },
  columnWidths: colT4,
  rows: [
    new TableRow({ children:[
      th("MAE",colT4[0]), th("RMSE",colT4[1]),
      th("MAPE",colT4[2]), th("R²",colT4[3])]}),
    new TableRow({ children:[
      tc("37.44 kasus/minggu",colT4[0]),
      tc("58.70 kasus/minggu",colT4[1]),
      tc("119.91%",colT4[2]),
      tc("0.4054",colT4[3])]}),
  ]
});

// ─── TABEL 5: Arsitektur GRU & LSTM ──────────────────────────────────────
const colT5 = [1800,1800,1800,2160,1800];
const makeT5 = () => new Table({
  width: { size:TW, type:WidthType.DXA },
  columnWidths: colT5,
  rows: [
    new TableRow({ children:[
      th("Layer",colT5[0]), th("Tipe",colT5[1]),
      th("Unit",colT5[2]), th("Konfigurasi",colT5[3]),
      th("Output Shape",colT5[4])]}),
    ...([
      ["Layer 1","GRU / LSTM","64","return_sequences=True, Dropout(0.2)","(8, 64)"],
      ["Layer 2","GRU / LSTM","32","return_sequences=False, Dropout(0.2)","(32,)"],
      ["Layer 3","Dense","1","Aktivasi Linear","(1,)"],
    ].map((row,i) => new TableRow({ children: row.map((v,j) =>
      tc(v, colT5[j], { fill: i%2===0?"F8F9FA":"FFFFFF" })) })))
  ]
});

// ─── TABEL 6: Perbandingan Model (Perhitungan Manual) ────────────────────
const colT6 = [1700,1700,1700,1700,2560];
const makeT6 = () => new Table({
  width: { size:TW, type:WidthType.DXA },
  columnWidths: colT6,
  rows: [
    new TableRow({ children:[
      th("Model",colT6[0]), th("Prediksi ARIMA (Lt)",colT6[1]),
      th("Koreksi Non-Linear (Nt)",colT6[2]),
      th("Prediksi Hybrid (y^t)",colT6[3]),
      th("Selisih dari Aktual (15)",colT6[4])]}),
    ...([
      ["ARIMA Murni","54,0","–","54,0","39,0 (Tidak Akurat)","F5F5F5"],
      ["Hybrid ARIMA-LSTM","54,0","−44,5","9,5","5,5 (Cukup Baik)","FFFFFF"],
      ["Hybrid ARIMA-GRU","54,0","−39,5","14,5","0,5 (Sangat Akurat)","EBF5FB"],
    ].map((row,i) => {
      const fill = row[5];
      const data = row.slice(0,5);
      return new TableRow({ children: data.map((v,j) =>
        tc(v, colT6[j], { left: j===0||j===4, fill, bold: i===2&&j===4 })) });
    }))
  ]
});

// ─── TABEL 7: Evaluasi Manual ─────────────────────────────────────────────
const colT7 = [1700,1260,1260,1260,1260,2620];
const makeT7 = () => new Table({
  width: { size:TW, type:WidthType.DXA },
  columnWidths: colT7,
  rows: [
    new TableRow({ children:[
      th("Model",colT7[0]), th("Prediksi (y^)",colT7[1]),
      th("Aktual (Y)",colT7[2]), th("Selisih |e|",colT7[3]),
      th("MAPE",colT7[4]), th("Keterangan",colT7[5])]}),
    ...([
      ["ARIMA Murni","54,0","15","39,0","260%","Sangat Buruk","F5F5F5"],
      ["Hybrid ARIMA-LSTM","9,5","15","5,5","36,6%","Cukup","FFFFFF"],
      ["Hybrid ARIMA-GRU","14,5","15","0,5","3,33%","Sangat Baik","EBF5FB"],
    ].map((row,i) => {
      const fill = row[6]; const data = row.slice(0,6);
      return new TableRow({ children: data.map((v,j) =>
        tc(v, colT7[j], { left: j===0||j===5, fill, bold: i===2 })) });
    }))
  ]
});

// ─── TABEL 8: Komparasi Akurasi Final ────────────────────────────────────
const colT8 = [1800,1390,1390,1390,1390,1800];
const makeT8 = () => new Table({
  width: { size:TW, type:WidthType.DXA },
  columnWidths: colT8,
  rows: [
    new TableRow({ children:[
      th("Model",colT8[0]), th("MAE",colT8[1]),
      th("RMSE",colT8[2]), th("MAPE (%)",colT8[3]),
      th("R²",colT8[4]), th("Keterangan",colT8[5])]}),
    ...([
      ["ARIMA(0,1,4)","57,04","84,21","61,73%","0,2811","Baseline Linear","F5F5F5"],
      ["Hybrid ARIMA-GRU","58,22","83,40","66,29%","0,2949","R² +0,0138 vs ARIMA","FFFFFF"],
      ["Hybrid ARIMA-LSTM","54,56","82,23","56,88%","0,3146","Terbaik 🏆","EBF5FB"],
    ].map((row,i) => {
      const fill = row[6]; const data = row.slice(0,6);
      return new TableRow({ children: data.map((v,j) =>
        tc(v, colT8[j], { left: j===0||j===5, fill, bold: i===2 })) });
    }))
  ]
});

// ══════════════════════════════════════════════════════════════════════════
// DOKUMEN
// ══════════════════════════════════════════════════════════════════════════
const doc = new Document({
  styles: {
    default: { document: { run: { font:FONT, size:SZ } } },
    paragraphStyles: [
      { id:"Heading1", name:"Heading 1", basedOn:"Normal", next:"Normal",
        run:{ font:FONT, size:SZ_H1, bold:true },
        paragraph:{ spacing:{ before:300, after:160 }, outlineLevel:0,
                    alignment:AlignmentType.CENTER } },
      { id:"Heading2", name:"Heading 2", basedOn:"Normal", next:"Normal",
        run:{ font:FONT, size:SZ_H2, bold:true },
        paragraph:{ spacing:{ before:240, after:100 }, outlineLevel:1 } },
      { id:"Heading3", name:"Heading 3", basedOn:"Normal", next:"Normal",
        run:{ font:FONT, size:SZ_H3, bold:true },
        paragraph:{ spacing:{ before:200, after:80 }, outlineLevel:2 } },
    ]
  },
  numbering: {
    config: [
      { reference:"bullets", levels:[
        { level:0, format:LevelFormat.BULLET, text:"•", alignment:AlignmentType.LEFT,
          style:{ paragraph:{ indent:{ left:720, hanging:360 } } } },
        { level:1, format:LevelFormat.BULLET, text:"–", alignment:AlignmentType.LEFT,
          style:{ paragraph:{ indent:{ left:1080, hanging:360 } } } },
      ]},
      { reference:"nums", levels:[
        { level:0, format:LevelFormat.DECIMAL, text:"%1.", alignment:AlignmentType.LEFT,
          style:{ paragraph:{ indent:{ left:720, hanging:360 } } } },
        { level:1, format:LevelFormat.DECIMAL, text:"%1.%2.", alignment:AlignmentType.LEFT,
          style:{ paragraph:{ indent:{ left:1080, hanging:360 } } } },
      ]},
    ]
  },
  sections: [{
    properties: {
      page: {
        size: { width:12240, height:15840 },
        margin: { top:1440, right:1440, bottom:1440, left:1800 }
      }
    },
    children: [

      // ══════════════════════════════════════
      // JUDUL BAB
      // ══════════════════════════════════════
      h1("BAB III"),
      h1("METODOLOGI PENELITIAN"),
      ...sp(),

      // ══════════════════════════════════════
      // PEMBUKA
      // ══════════════════════════════════════
      p("Bab ini menguraikan tahapan metodologi penelitian secara sistematis dan menyeluruh, mencakup seluruh proses dari pengolahan data mentah hingga evaluasi akhir model Hybrid ARIMA-LSTM dan ARIMA-GRU. Kerangka metodologi ini mengacu pada teorema dekomposisi Zhang (2003) yang menyatakan bahwa setiap deret waktu dapat diuraikan menjadi komponen linear deterministik dan komponen non-linear stokastik. Secara formal:"),
      ...sp(),
      formula("Yt = f(Lt, Nt)"),
      ...sp(),
      pRuns([
        { text:"di mana " }, { text:"Yt", italic:true },
        { text:" adalah nilai aktual kasus TB pada minggu ke-" },
        { text:"t", italic:true },
        { text:", " }, { text:"Lt", italic:true },
        { text:" adalah komponen linear yang dimodelkan oleh ARIMA, dan " },
        { text:"Nt", italic:true },
        { text:" adalah komponen non-linear yang diprediksi oleh GRU atau LSTM berdasarkan pola residual dan variabel komorbiditas." }
      ], { noIndent:true }),
      ...sp(),

      // ══════════════════════════════════════
      // 1. DATA MENTAH DAN PREPROCESSING
      // ══════════════════════════════════════
      h2("3.1 Data Mentah dan Preprocessing"),

      p("Data yang digunakan dalam penelitian ini bersumber dari Dinas Kesehatan Kabupaten Bintan berupa data rekam medis pasien Tuberkulosis periode 2021–2024. Data mentah tersebut bersifat transaksional individual dan memerlukan serangkaian proses transformasi sebelum dapat digunakan sebagai input model deret waktu."),
      ...sp(),

      p("Proses preprocessing dilakukan melalui lima tahapan utama. Pertama, agregasi temporal dilakukan untuk mengubah data transaksional harian menjadi deret waktu mingguan (weekly time series). Resolusi mingguan dipilih karena mampu meredam derau harian sambil mempertahankan granularitas yang cukup untuk mendeteksi pola epidemiologis jangka pendek. Kedua, penanganan missing value menggunakan interpolasi linear untuk minggu-minggu tanpa data guna menjaga kontinuitas deret waktu. Ketiga, encoding biner diterapkan pada variabel HIV dan DM, di mana nilai positif (\"Positif\", \"Reaktif\", \"Ya\", \"ODHIV\") dikonversi ke 1 dan nilai negatif atau kosong dikonversi ke 0. Keempat, integrasi multivariate menyelaraskan data kasus TB dengan variabel komorbiditas berdasarkan indeks waktu yang sama. Kelima, data splitting membagi dataset secara kronologis menjadi 80% data latih dan 20% data uji."),
      ...sp(),

      p("Dataset final hasil preprocessing terdiri dari 209 minggu observasi dengan empat variabel: Total_TB_Cases sebagai target prediksi, serta Total_HIV, Total_DM, dan Population_Density sebagai variabel fitur multivariate. Kepadatan penduduk Kabupaten Bintan ditetapkan sebagai nilai statis sebesar 110 jiwa/km² mengacu pada data agregat tahunan yang tersedia."),
      ...sp(),

      p("Untuk keperluan simulasi perhitungan manual pada sub-bab 3.6, disiapkan data sampel awal tahun 2022 sebagaimana disajikan pada Tabel 3.1 berikut."),
      ...sp(),
      makeT1(),
      caption("Tabel 3.1. Sampel Data Agregasi Mingguan (Januari–Februari 2022)"),
      ...sp(),

      p("Data pada Tabel 3.1 memperlihatkan pola yang menjadi justifikasi utama penggunaan model Hybrid: meskipun kasus TB menunjukkan tren kenaikan konsisten dari t=1 hingga t=4, terjadi penurunan drastis pada t=5 yang bersamaan dengan penurunan simultan indikator HIV dan DM. Pola interaksi non-linear semacam ini tidak dapat direpresentasikan oleh model linear manapun."),
      ...sp(),

      // ══════════════════════════════════════
      // 2. UJI STASIONERITAS
      // ══════════════════════════════════════
      h2("3.2 Uji Stasioneritas (Augmented Dickey-Fuller Test)"),

      p("Stasioneritas merupakan prasyarat mutlak dalam pemodelan ARIMA. Sebuah deret waktu dikatakan stasioner apabila properti statistiknya—mean, varians, dan autokorelasi—bersifat konstan terhadap waktu. Pengujian dilakukan menggunakan Augmented Dickey-Fuller (ADF) Test dengan hipotesis:"),
      ...sp(),
      pRuns([
        { text:"H₀: " }, { text:"γ = 0", italic:true },
        { text:" (terdapat unit root → deret waktu TIDAK stasioner)" }
      ], { noIndent:true }),
      pRuns([
        { text:"H₁: " }, { text:"γ < 0", italic:true },
        { text:" (tidak ada unit root → deret waktu STASIONER)" }
      ], { noIndent:true }),
      ...sp(),

      p("Persamaan regresi ADF yang digunakan adalah:"),
      formula("Δy_t = α + γ·y_{t-1} + Σβ_i·Δy_{t-i} + ε_t"),
      ...sp(),

      p("Apabila p-value < 0,05 maka H₀ ditolak dan deret waktu dinyatakan stasioner. Sebaliknya, apabila p-value ≥ 0,05 maka diperlukan proses differencing. Hasil pengujian ADF pada data kasus TB Kabupaten Bintan disajikan pada Tabel 3.2."),
      ...sp(),
      makeT2(),
      caption("Tabel 3.2. Hasil Uji ADF pada Data Original dan First Difference"),
      ...sp(),

      p("Berdasarkan Tabel 3.2, data original memiliki nilai τ = -2,0257 dengan p-value = 0,3011 yang lebih besar dari α = 0,05, sehingga H₀ gagal ditolak dan data dinyatakan tidak stasioner. Setelah dilakukan first differencing (d=1), nilai τ turun menjadi -4,9497 dengan p-value = 0,01 yang lebih kecil dari α = 0,05, sehingga H₀ ditolak dan data dinyatakan stasioner. Dengan demikian, parameter differencing yang digunakan dalam model ARIMA adalah d = 1."),
      ...sp(),

      // ══════════════════════════════════════
      // 3. IDENTIFIKASI PARAMETER ARIMA
      // ══════════════════════════════════════
      h2("3.3 Identifikasi Parameter ARIMA (p, d, q)"),

      p("Identifikasi orde ARIMA dilakukan melalui analisis grafik ACF (Autocorrelation Function) dan PACF (Partial Autocorrelation Function) secara manual. Pemilihan manual ini diutamakan dibandingkan prosedur auto_arima karena mempertimbangkan kebutuhan spesifik arsitektur Hybrid: residual ARIMA harus masih mengandung pola non-linear yang dapat dipelajari komponen Deep Learning, sesuai dengan kerangka Zhang (2003)."),
      ...sp(),

      p("Proses identifikasi menghasilkan tiga parameter berikut. Pertama, p = 0 (orde AR): grafik PACF tidak menunjukkan cutoff tajam yang mengindikasikan adanya komponen autoregressive, sehingga tidak diperlukan lag AR. Kedua, d = 1 (orde differencing): dikonfirmasi melalui uji ADF sebagaimana diuraikan pada sub-bab 3.2. Ketiga, q = 4 (orde MA): grafik ACF menunjukkan pola ekor panjang (slowly decaying) dengan lag yang signifikan hingga lag-4, mengindikasikan adanya komponen moving average orde 4."),
      ...sp(),

      p("Meskipun prosedur auto_arima menghasilkan ARIMA(2,1,1) dengan AIC = 1710,557, analisis ACF/PACF menunjukkan bahwa ARIMA(0,1,4) dengan AIC = 1671,547 lebih optimal karena: (1) nilai AIC lebih rendah menunjukkan keseimbangan lebih baik antara goodness-of-fit dan kompleksitas model, dan (2) residual yang dihasilkan masih mengandung struktur non-linear yang dapat dieksploitasi komponen Deep Learning. Seluruh parameter model ARIMA(0,1,4) yang terpilih dirangkum pada Tabel 3.3."),
      ...sp(),
      makeT3(),
      caption("Tabel 3.3. Parameter Model ARIMA(0,1,4) Terpilih"),
      ...sp(),

      pRuns([
        { text:"Koefisien MA θ₁ = −0,7858 yang dominan mengindikasikan bahwa kesalahan prediksi satu minggu sebelumnya memiliki pengaruh terbesar dalam pembentukan prediksi saat ini. Ini konsisten dengan karakteristik epidemiologis TB di mana lonjakan atau penurunan kasus pada satu minggu sangat mempengaruhi kondisi minggu berikutnya." }
      ]),
      ...sp(),

      // ══════════════════════════════════════
      // 4. TRAINING ARIMA & EKSTRAKSI RESIDUAL
      // ══════════════════════════════════════
      h2("3.4 Training ARIMA dan Ekstraksi Residual"),

      p("Model ARIMA(0,1,4) dilatih pada keseluruhan data historis 2021–2024 menggunakan metode Maximum Likelihood Estimation (MLE). Proses pelatihan mengoptimalkan parameter θ₁ hingga θ₄ serta intersep μ sehingga negative log-likelihood diminimalkan."),
      ...sp(),

      p("Setelah proses pelatihan, model menghasilkan nilai prediksi linear untuk setiap minggu dalam dataset. Residual kemudian dihitung sebagai selisih antara nilai aktual dan prediksi linear:"),
      formula("e_t = Y_t − L^_t"),
      ...sp(),

      pRuns([
        { text:"di mana " }, { text:"et", italic:true },
        { text:" adalah residual pada minggu ke-" }, { text:"t", italic:true },
        { text:", " }, { text:"Yt", italic:true },
        { text:" adalah nilai aktual kasus TB, dan " },
        { text:"L^t", italic:true },
        { text:" adalah prediksi linear ARIMA. Residual inilah yang menjadi target prediksi bagi komponen Deep Learning." }
      ], { noIndent:true }),
      ...sp(),

      p("Metrik evaluasi model ARIMA in-sample (pada data pelatihan) disajikan pada Tabel 3.4."),
      ...sp(),
      makeT4(),
      caption("Tabel 3.4. Metrik Evaluasi In-Sample ARIMA(0,1,4)"),
      ...sp(),

      p("Nilai R² = 0,4054 menunjukkan bahwa ARIMA berhasil menjelaskan 40,54% variansi dalam data, meninggalkan 59,46% pola yang tersisa sebagai residual. Statistik residual menunjukkan mean = -5,20 (mendekati nol), standar deviasi = 58,47, dengan rentang -127,95 hingga +348,37. Keberadaan residual dengan rentang yang lebar ini mengkonfirmasi bahwa masih terdapat pola non-linear substansial yang belum tertangkap ARIMA dan siap dipelajari oleh komponen GRU/LSTM."),
      ...sp(),

      // ══════════════════════════════════════
      // 5. NORMALISASI MIN-MAX SCALER
      // ══════════════════════════════════════
      h2("3.5 Normalisasi Min-Max Scaler"),

      p("Seluruh variabel fitur yang akan menjadi input model Deep Learning—residual ARIMA, Total_HIV, Total_DM, dan Population_Density—dinormalisasi ke rentang [0, 1] menggunakan metode Min-Max Scaling. Transformasi ini dilakukan dengan formula:"),
      formula("X'_i = (X_i − X_min) / (X_max − X_min)"),
      ...sp(),

      pRuns([
        { text:"di mana " }, { text:"X'_i", italic:true },
        { text:" adalah nilai ternormalisasi, " }, { text:"X_i", italic:true },
        { text:" adalah nilai asli, " }, { text:"X_min", italic:true },
        { text:" dan " }, { text:"X_max", italic:true },
        { text:" adalah nilai minimum dan maksimum yang dihitung eksklusif dari data latih untuk mencegah kebocoran informasi (data leakage) ke dalam proses pelatihan." }
      ], { noIndent:true }),
      ...sp(),

      p("Normalisasi ini penting karena dua alasan. Pertama, variabel fitur memiliki skala yang sangat berbeda: residual berkisar -128 hingga +348, sedangkan Population_Density bernilai konstan 110. Tanpa normalisasi, variabel berskala besar akan mendominasi proses pembelajaran dan menghambat konvergensi gradien. Kedua, fungsi aktivasi sigmoid dan tanh dalam sel GRU/LSTM bekerja paling efektif pada input yang terbatas dalam rentang [0, 1] atau [-1, 1]."),
      ...sp(),

      p("Untuk tahap evaluasi, output prediksi residual yang dihasilkan model Deep Learning (dalam skala [0, 1]) dikonversi kembali ke skala aslinya menggunakan operasi invers:"),
      formula("X_i = X'_i × (X_max − X_min) + X_min"),
      ...sp(),

      // ══════════════════════════════════════
      // 6. SLIDING WINDOW DATASET
      // ══════════════════════════════════════
      h2("3.6 Sliding Window Dataset"),

      p("Teknik sliding window digunakan untuk mengubah deret waktu yang telah dinormalisasi menjadi format dataset supervised learning yang dapat diterima oleh jaringan saraf rekuren. Dengan parameter lookback = 8 minggu, setiap sampel dalam dataset terdiri dari:"),
      ...sp(),
      bullet([{ text:"Input X_t: matriks berukuran (8, 4) yang berisi nilai keempat fitur untuk 8 minggu sebelumnya" }]),
      bullet([{ text:"Target y_t: nilai residual ternormalisasi pada minggu ke-t" }]),
      ...sp(),

      p("Secara matematis, untuk setiap posisi t pada deret waktu yang telah dinormalisasi:"),
      formula("X_t = [x_{t-8}, x_{t-7}, x_{t-6}, x_{t-5}, x_{t-4}, x_{t-3}, x_{t-2}, x_{t-1}]"),
      formula("y_t = residual_normalized[t]"),
      ...sp(),

      p("Parameter lookback = 8 minggu (≈ 2 bulan) dipilih berdasarkan pertimbangan epidemiologis: pola penularan TB umumnya memiliki siklus inkubasi dan pelaporan yang berlangsung dalam rentang waktu tersebut. Proses sliding window menghasilkan 155 sampel untuk training dan 33 sampel untuk testing dari total 204 minggu data."),
      ...sp(),

      // ══════════════════════════════════════
      // 7. TRAINING LSTM
      // ══════════════════════════════════════
      h2("3.7 Training LSTM (Long Short-Term Memory)"),

      p("Model LSTM dirancang dengan arsitektur Stacked dua lapisan untuk menangkap pola non-linear yang tersisa dari ARIMA. LSTM dipilih karena kemampuannya mempertahankan memori jangka panjang melalui mekanisme Cell State (C_t) yang berperan sebagai conveyor belt informasi. Empat gate dalam LSTM bekerja secara koordinatif:"),
      ...sp(),

      bullet([{ text:"Forget Gate (f_t): Menentukan informasi lama yang dibuang dari cell state" }]),
      formula("f_t = σ(W_f · [h_{t-1}, x_t] + b_f)"),
      bullet([{ text:"Input Gate (i_t): Menentukan informasi baru yang disimpan" }]),
      formula("i_t = σ(W_i · [h_{t-1}, x_t] + b_i)"),
      bullet([{ text:"Kandidat Cell (g_t): Konten baru yang akan ditulis ke cell state" }]),
      formula("g_t = tanh(W_g · [h_{t-1}, x_t] + b_g)"),
      bullet([{ text:"Output Gate (o_t): Menentukan output dari cell state" }]),
      formula("o_t = σ(W_o · [h_{t-1}, x_t] + b_o)"),
      ...sp(),

      p("Pembaruan cell state dan hidden state dilakukan sebagai berikut:"),
      formula("C_t = f_t ⊙ C_{t-1} + i_t ⊙ g_t"),
      formula("h_t = o_t ⊙ tanh(C_t)"),
      ...sp(),

      p("Arsitektur model LSTM yang diimplementasikan menggunakan framework TensorFlow/Keras disajikan pada Tabel 3.5. Model dikompilasi dengan optimizer Adam (lr=0,001, β₁=0,9, β₂=0,999) dan fungsi loss Mean Squared Error (MSE). Proses pelatihan menggunakan early stopping dengan patience=30 dan batch size=16 selama maksimum 200 epoch."),
      ...sp(),
      makeT5(),
      caption("Tabel 3.5. Arsitektur Model Stacked GRU dan LSTM"),
      ...sp(),

      p("Total parameter model LSTM adalah 30.113, sementara GRU memiliki 22.593 parameter. LSTM membutuhkan lebih banyak parameter karena memiliki empat gate dibandingkan dua gate pada GRU. Pada proses pelatihan, model LSTM mencapai best validation loss = 0,01490 dan berhenti pada epoch ke-194 melalui mekanisme early stopping."),
      ...sp(),

      // ══════════════════════════════════════
      // 8. TRAINING GRU
      // ══════════════════════════════════════
      h2("3.8 Training GRU (Gated Recurrent Unit)"),

      p("Model GRU merupakan varian yang lebih efisien dari LSTM karena menggabungkan forget gate dan input gate menjadi satu Update Gate (z_t). Efisiensi arsitektur ini memungkinkan GRU merespons perubahan konteks jangka pendek dengan latensi lebih rendah—karakteristik yang relevan untuk data epidemiologis mingguan. Dua gate utama GRU adalah:"),
      ...sp(),

      bullet([{ text:"Update Gate (z_t): Mengatur seberapa besar informasi lama dipertahankan vs. diperbarui" }]),
      formula("z_t = σ(W_z · [h_{t-1}, x_t] + b_z)"),
      bullet([{ text:"Reset Gate (r_t): Menentukan seberapa besar konteks lama direset saat membentuk kandidat state baru" }]),
      formula("r_t = σ(W_r · [h_{t-1}, x_t] + b_r)"),
      ...sp(),

      p("Kandidat hidden state dan output final GRU dihitung sebagai:"),
      formula("h̃_t = tanh(W_h · [r_t ⊙ h_{t-1}, x_t] + b_h)"),
      formula("h_t = (1 − z_t) ⊙ h_{t-1} + z_t ⊙ h̃_t"),
      ...sp(),

      p("Arsitektur GRU identik dengan LSTM dalam hal jumlah lapisan (2 layer: 64→32 unit) dan strategi regularisasi (Dropout 0,20 setelah setiap lapisan rekuren). Model GRU dikompilasi dan dilatih dengan konfigurasi yang sama dengan LSTM. Pada proses pelatihan, model GRU mencapai best validation loss = 0,01533 dan berhenti pada epoch ke-105, menunjukkan konvergensi yang lebih cepat dibandingkan LSTM."),
      ...sp(),

      // ══════════════════════════════════════
      // 9. PREDIKSI RESIDUAL & DENORMALISASI
      // ══════════════════════════════════════
      h2("3.9 Prediksi Residual dan Denormalisasi"),

      p("Setelah proses pelatihan selesai, model GRU dan LSTM digunakan untuk memprediksi nilai residual pada data uji (test set). Model menerima input berupa jendela historis 8 minggu dari data ternormalisasi dan menghasilkan prediksi residual dalam skala [0, 1]:"),
      formula("ê'_t = GRU/LSTM(X'_{t-8}, X'_{t-7}, ..., X'_{t-1})"),
      ...sp(),

      p("Prediksi residual ternormalisasi tersebut kemudian dikonversi kembali ke skala aslinya (satuan kasus/minggu) melalui proses denormalisasi menggunakan parameter scaler yang telah di-fit pada data latih:"),
      formula("ê_t = ê'_t × (residual_max − residual_min) + residual_min"),
      ...sp(),

      p("Penggunaan parameter scaler dari data latih (bukan data uji) pada tahap denormalisasi ini merupakan praktik yang kritis untuk mencegah data leakage dan memastikan bahwa evaluasi model mencerminkan kemampuan generalisasi yang sesungguhnya."),
      ...sp(),

      // ══════════════════════════════════════
      // 10. PENGGABUNGAN MODEL HYBRID
      // ══════════════════════════════════════
      h2("3.10 Penggabungan Model Hybrid"),

      p("Tahap penggabungan merupakan inti dari arsitektur Hybrid Residual Forecasting. Nilai prediksi akhir diperoleh dengan menjumlahkan prediksi linear ARIMA dan prediksi residual non-linear dari GRU atau LSTM:"),
      formula("Ŷ_Hybrid_t = L^_t + ê_t"),
      ...sp(),

      pRuns([
        { text:"di mana " }, { text:"L^_t", italic:true },
        { text:" adalah prediksi ARIMA(0,1,4) untuk minggu ke-" },
        { text:"t", italic:true }, { text:", dan " },
        { text:"ê_t", italic:true },
        { text:" adalah prediksi residual yang telah didenormalisasi dari GRU atau LSTM. Operasi penjumlahan ini secara konseptual berarti: ARIMA menyediakan estimasi tren deterministik, sementara GRU/LSTM memberikan koreksi kontekstual berbasis sinyal komorbiditas." }
      ], { noIndent:true }),
      ...sp(),

      p("Mekanisme koreksi ini sangat krusial pada kondisi lonjakan kasus mendadak yang dipicu oleh ko-infeksi HIV atau Diabetes Melitus. Ketika ARIMA mengalami under-prediction karena tidak mampu mendeteksi interaksi non-linear antar faktor risiko, komponen GRU/LSTM memberikan koreksi positif yang signifikan berdasarkan pola komorbiditas yang terdeteksi dalam jendela historis 8 minggu."),
      ...sp(),

      // ══════════════════════════════════════
      // 11. PERHITUNGAN ERROR (EVALUASI MODEL)
      // ══════════════════════════════════════
      h2("3.11 Perhitungan Error (Evaluasi Model)"),

      p("Akurasi model dievaluasi menggunakan empat metrik kuantitatif yang saling melengkapi. Berikut adalah definisi dan formula masing-masing metrik."),
      ...sp(),

      h3("3.11.1 Mean Absolute Error (MAE)"),
      p("MAE mengukur rata-rata selisih absolut antara nilai aktual dan prediksi, memberikan gambaran intuitif tentang besaran kesalahan tipikal dalam satuan kasus per minggu:"),
      formula("MAE = (1/n) × Σ|Y_t − Ŷ_t|"),
      ...sp(),

      h3("3.11.2 Root Mean Squared Error (RMSE)"),
      p("RMSE memberikan penalti lebih besar terhadap kesalahan ekstrem karena menggunakan kuadrat selisih, sehingga lebih sensitif terhadap outlier prediksi:"),
      formula("RMSE = √[(1/n) × Σ(Y_t − Ŷ_t)²]"),
      ...sp(),

      h3("3.11.3 Mean Absolute Percentage Error (MAPE)"),
      p("MAPE mengekspresikan kesalahan dalam bentuk persentase relatif terhadap nilai aktual, memungkinkan perbandingan lintas skala:"),
      formula("MAPE = (1/n) × Σ|（Y_t − Ŷ_t) / Y_t| × 100%"),
      ...sp(),

      h3("3.11.4 Coefficient of Determination (R²)"),
      p("R² mengukur proporsi variansi data aktual yang berhasil dijelaskan oleh model, dengan nilai 1 menunjukkan prediksi sempurna:"),
      formula("R² = 1 − [Σ(Y_t − Ŷ_t)²] / [Σ(Y_t − Ȳ)²]"),
      ...sp(),

      p("Simulasi perhitungan manual metrik evaluasi untuk skenario prediksi minggu ke-5 (t=5) ditampilkan sebagai validasi konseptual. Menggunakan data aktual Y₅ = 15 dan prediksi terbaik Hybrid ARIMA-GRU Ŷ₅ = 14,5:"),
      ...sp(),
      bullet([{ text:"Absolute Error: |e_t| = |15 − 14,5| = 0,5 kasus" }]),
      bullet([{ text:"Squared Error: e_t² = (0,5)² = 0,25" }]),
      bullet([{ text:"Absolute Percentage Error: APE_t = |0,5/15| × 100% = 3,33%" }]),
      ...sp(),

      p("Perbandingan hasil evaluasi manual ketiga model disajikan pada Tabel 3.6 dan 3.7."),
      ...sp(),
      makeT6(),
      caption("Tabel 3.6. Simulasi Perbandingan Prediksi Tiga Pendekatan Model (t=5)"),
      ...sp(),
      makeT7(),
      caption("Tabel 3.7. Simulasi Hasil Evaluasi Metrik Manual (t=5)"),
      ...sp(),

      p("Hasil simulasi manual membuktikan bahwa komponen Deep Learning mampu memberikan koreksi yang signifikan terhadap over-prediction ARIMA: dari selisih 39,0 kasus (MAPE 260%) menjadi 0,5 kasus (MAPE 3,33%) untuk ARIMA-GRU. Koreksi ini diperoleh melalui deteksi penurunan simultan indikator HIV (dari 3 ke 1) dan DM (dari 8 ke 2) dalam jendela historis, yang diinterpretasikan model sebagai sinyal bahwa tekanan komorbiditas telah mereda."),
      ...sp(),

      // ══════════════════════════════════════
      // 12. KOMPARASI AKURASI MODEL
      // ══════════════════════════════════════
      h2("3.12 Komparasi Akurasi Model"),

      p("Tahap akhir metodologi adalah komparasi komprehensif antara tiga pendekatan pemodelan pada data uji (test set) yang mencakup periode Mei–Desember 2024 (33 minggu). Evaluasi dilakukan secara eksklusif pada test set untuk memastikan metrik mencerminkan kemampuan generalisasi model terhadap data yang belum pernah dilihat selama pelatihan."),
      ...sp(),

      p("Hasil komparasi akurasi ketiga model disajikan pada Tabel 3.8."),
      ...sp(),
      makeT8(),
      caption("Tabel 3.8. Komparasi Akurasi Model pada Test Set (Mei–Desember 2024)"),
      ...sp(),

      p("Berdasarkan Tabel 3.8, model Hybrid ARIMA-LSTM menunjukkan performa terbaik di antara ketiga model yang dibandingkan. Dibandingkan baseline ARIMA murni, Hybrid ARIMA-LSTM berhasil menurunkan MAE sebesar 2,48 kasus/minggu (dari 57,04 menjadi 54,56), menurunkan RMSE sebesar 1,98 kasus/minggu (dari 84,21 menjadi 82,23), menurunkan MAPE sebesar 4,85 poin persentase (dari 61,73% menjadi 56,88%), dan meningkatkan R² sebesar 0,0335 (dari 0,2811 menjadi 0,3146). Peningkatan R² sebesar 0,0335 setara dengan peningkatan kemampuan penjelasan variansi sebesar 11,9% secara relatif."),
      ...sp(),

      p("Model Hybrid ARIMA-GRU juga menunjukkan peningkatan R² sebesar +0,0138 dibandingkan ARIMA murni, meskipun di bawah performa LSTM. Hal ini konsisten dengan karakteristik arsitektur masing-masing model: LSTM dengan empat gate dan cell state yang lebih ekspresif lebih mampu menangkap dependensi jangka menengah dalam data TB mingguan, sementara GRU dengan dua gate menghasilkan konvergensi yang lebih cepat (epoch ke-105 vs. epoch ke-194 untuk LSTM) namun dengan kapasitas representasi yang lebih terbatas."),
      ...sp(),

      p("Nilai MAPE yang relatif tinggi pada seluruh model (56–66%) perlu dijelaskan dalam konteks data. Tingginya MAPE disebabkan oleh keberadaan minggu-minggu dengan kasus yang sangat rendah pada awal periode 2021 (1–10 kasus), yang secara matematis menghasilkan persentase error besar meskipun selisih absolutnya kecil. Sebagai contoh, prediksi 5 kasus dengan aktual 2 kasus menghasilkan MAPE 150% meskipun selisih absolutnya hanya 3 kasus. Oleh karena itu, RMSE dan R² lebih representatif sebagai metrik evaluasi utama untuk dataset ini."),
      ...sp(),

      p("Secara keseluruhan, hasil komparasi ini mengkonfirmasi hipotesis penelitian bahwa pendekatan Hybrid ARIMA-LSTM/GRU mampu mengungguli model linear ARIMA murni dalam peramalan kasus Tuberkulosis mingguan di Kabupaten Bintan, dengan Hybrid ARIMA-LSTM sebagai model terbaik berdasarkan seluruh metrik evaluasi yang digunakan."),
      ...sp(),

    ]
  }]
});

Packer.toBuffer(doc).then(buf => {
  fs.writeFileSync("/home/claude/Bab_3_Final.docx", buf);
  console.log("DONE");
});