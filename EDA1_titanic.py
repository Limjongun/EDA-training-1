# ============================================================
# TITANIC EDA PROJECT
# Exploratory Data Analysis pada Dataset Titanic
# ============================================================

# Import library yang dibutuhkan
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# ============================================================
# 1. LOAD DATASET
# ============================================================

# Load dataset Titanic dari library seaborn
df = sns.load_dataset('titanic')

# Menampilkan 5 data pertama
print(df.head())

# Menampilkan 5 data terakhir
print(df.tail())

# Jika output muncul, berarti dataset berhasil dibaca


# ============================================================
# 2. CEK UKURAN DATASET
# ============================================================

# df.shape digunakan untuk melihat jumlah baris dan kolom
# Output format: (jumlah_baris, jumlah_kolom)
print("Shape dataset:")
print(df.shape)

# Pada dataset Titanic seaborn:
# terdapat 891 baris dan 15 kolom


# ============================================================
# 3. CEK NAMA KOLOM
# ============================================================

# df.columns digunakan untuk melihat semua nama kolom
print("Kolom dataset:")
print(df.columns)

# Kolom yang tersedia antara lain:
# survived, pclass, sex, age, sibsp, parch, fare,
# embarked, class, who, adult_male, deck, embark_town,
# alive, dan alone


# ============================================================
# 4. CEK INFORMASI DATASET
# ============================================================

# df.info() digunakan untuk melihat:
# - jumlah baris
# - jumlah kolom
# - tipe data setiap kolom
# - jumlah data non-null
# - penggunaan memory
print("Info dataset:")
print(df.info())

# Dari df.info(), kita bisa melihat bahwa beberapa kolom
# memiliki jumlah non-null yang berbeda.
# Artinya, ada beberapa kolom yang memiliki missing value.


# ============================================================
# 5. CEK STATISTIK DESKRIPTIF
# ============================================================

# df.describe() digunakan untuk melihat statistik dasar
# pada kolom numerik, seperti:
# - count
# - mean
# - standard deviation
# - minimum
# - Q1 / 25%
# - median / 50%
# - Q3 / 75%
# - maximum
print("Statistik deskriptif:")
print(df.describe())

# Bagian ini berguna untuk memahami skala data,
# nilai minimum, maksimum, rata-rata, dan kemungkinan outlier.


# ============================================================
# 6. CEK MISSING VALUE
# ============================================================

# Mengecek jumlah missing value per kolom
print("Missing value per kolom:")
print(df.isnull().sum())

# Menghitung persentase missing value per kolom
missing_percent = df.isnull().sum() / len(df) * 100

print("Persentase missing value:")
print(missing_percent)

# Insight:
# Kolom deck memiliki missing value sangat besar, sekitar 77%.
# Kolom age juga memiliki missing value cukup banyak.
# Kolom embarked dan embark_town hanya memiliki sedikit missing value.


# ============================================================
# 7. CEK DATA DUPLIKAT
# ============================================================

# Mengecek jumlah baris duplikat
print("Jumlah data duplikat:")
print(df.duplicated().sum())

# Menampilkan baris yang terdeteksi duplikat
duplicated_rows = df[df.duplicated()]

print("Data duplikat:")
print(duplicated_rows)

# Catatan:
# Pada EDA, duplicated data perlu dicek karena bisa memengaruhi hasil analisis.
# Namun untuk dataset Titanic dari seaborn, beberapa baris bisa terlihat mirip
# karena tidak ada kolom nama penumpang.


# ============================================================
# 8. ANALISIS TARGET: SURVIVED
# ============================================================

# Kolom survived adalah target utama:
# 0 = tidak selamat
# 1 = selamat

print("Distribusi survived dalam persen:")
print(df['survived'].value_counts(normalize=True) * 100)

# Visualisasi jumlah penumpang yang selamat dan tidak selamat
sns.countplot(data=df, x='survived')
plt.title("Distribusi Survival Penumpang Titanic")
plt.xlabel("Survived: 0 = Tidak Selamat, 1 = Selamat")
plt.ylabel("Jumlah Penumpang")
plt.show()

# Insight:
# Lebih banyak penumpang yang tidak selamat.
# Sekitar 61% tidak selamat dan sekitar 38% selamat.
# Ini menunjukkan target survived tidak sepenuhnya seimbang.


# ============================================================
# 9. ANALISIS FITUR KATEGORIKAL
# ============================================================

# Fitur kategorikal adalah fitur yang berisi kategori,
# bukan angka kontinu.
#
# Contoh:
# sex      = male/female
# class    = First/Second/Third
# embarked = S/C/Q
# alone    = True/False

kolom_kategori = ['sex', 'class', 'embarked', 'alone']

for column in kolom_kategori:
    print(f"Value count untuk {column}:")
    print(df[column].value_counts())
    print()

    sns.countplot(data=df, x=column)
    plt.title(f"Distribusi {column}")
    plt.xlabel(column)
    plt.ylabel("Jumlah")
    plt.show()

# Insight sementara:
# - Jumlah pria lebih banyak daripada wanita.
# - Penumpang kelas 3 adalah yang paling banyak.
# - Embarked S adalah pelabuhan keberangkatan paling dominan.
# - Lebih banyak penumpang yang bepergian sendiri dibanding bersama keluarga.


# ============================================================
# 10. FITUR KATEGORIKAL VS SURVIVED
# ============================================================

# Bagian ini digunakan untuk melihat hubungan fitur kategorikal
# dengan kemungkinan penumpang selamat atau tidak.

for column in kolom_kategori:
    sns.countplot(data=df, x=column, hue='survived')
    plt.title(f"{column} vs Survived")
    plt.xlabel(column)
    plt.ylabel("Jumlah")
    plt.legend(title="Survived", labels=["Tidak Selamat", "Selamat"])
    plt.show()

# Insight:
# - Pria jauh lebih banyak yang tidak selamat.
# - Wanita memiliki jumlah selamat yang lebih tinggi.
# - Penumpang kelas 3 memiliki jumlah tidak selamat paling besar.
# - Penumpang dari embarked S memiliki jumlah tidak selamat paling tinggi,
#   kemungkinan karena jumlah penumpang dari S memang paling banyak.
# - Penumpang yang sendirian cenderung lebih banyak tidak selamat.


# ============================================================
# 11. ANALISIS FITUR NUMERIK
# ============================================================

# Fitur numerik adalah fitur berbentuk angka.
#
# age   = umur penumpang
# fare  = harga tiket
# sibsp = jumlah saudara/pasangan di kapal
# parch = jumlah orang tua/anak di kapal

numeric_column = ['age', 'fare', 'sibsp', 'parch']

for column in numeric_column:
    plt.figure(figsize=(6, 4))
    sns.histplot(data=df, x=column, kde=True)
    plt.title(f"Distribusi {column}")
    plt.xlabel(column)
    plt.ylabel("Frequency")
    plt.show()

# Insight:
# - Umur penumpang banyak berada di kisaran dewasa muda.
# - Fare memiliki distribusi miring ke kanan atau right-skewed.
# - Ada beberapa nilai fare yang sangat tinggi, sehingga kemungkinan ada outlier.
# - Kolom sibsp dan parch banyak bernilai 0,
#   artinya banyak penumpang tidak membawa saudara/pasangan/orang tua/anak.


# ============================================================
# 12. FITUR NUMERIK VS SURVIVED
# ============================================================

# Boxplot digunakan untuk melihat hubungan fitur numerik
# dengan target survived.
#
# Dari boxplot, kita bisa melihat:
# - median
# - Q1 dan Q3
# - sebaran data
# - outlier

for column in numeric_column:
    plt.figure(figsize=(6, 4))
    sns.boxplot(data=df, x='survived', y=column)
    plt.title(f"{column} vs Survived")
    plt.xlabel("Survived")
    plt.ylabel(column)
    plt.show()

# Insight:
# - Fare penumpang yang selamat cenderung lebih tinggi.
# - Ini mungkin berkaitan dengan class, karena tiket mahal biasanya berada
#   pada kelas yang lebih tinggi.
# - Age perlu dianalisis lebih hati-hati karena terdapat missing value.
# - Sibsp dan parch dapat menunjukkan apakah keberadaan keluarga
#   berpengaruh terhadap survival.


# ============================================================
# 13. CORRELATION HEATMAP
# ============================================================

# Karena correlation hanya bisa dihitung pada data numerik,
# maka kita ambil hanya kolom bertipe int64 dan float64.

numeric_df = df.select_dtypes(include=['int64', 'float64'])

# Menghitung korelasi antar fitur numerik
correlation = numeric_df.corr()

print("Correlation matrix:")
print(correlation)

# Visualisasi korelasi menggunakan heatmap
plt.figure(figsize=(10, 7))
sns.heatmap(correlation, annot=True, fmt=".2f")
plt.title("Correlation Heatmap Titanic Dataset")
plt.show()

# Penjelasan korelasi:
# Nilai korelasi berada di antara -1 sampai 1.
#
#  1  = hubungan positif sangat kuat
#  0  = hampir tidak ada hubungan linear
# -1  = hubungan negatif sangat kuat
#
# Pada Titanic, korelasi numerik saja belum cukup,
# karena fitur penting seperti sex dan class masih berbentuk kategorikal.


# ============================================================
# 14. SURVIVAL RATE BERDASARKAN KATEGORI
# ============================================================

# Survival rate dihitung dengan rata-rata kolom survived.
# Karena survived berisi 0 dan 1:
# mean survived = proporsi yang selamat.

print("Survival rate berdasarkan class:")
print(df.groupby('class')['survived'].mean() * 100)

print("Survival rate berdasarkan embarked:")
print(df.groupby('embarked')['survived'].mean() * 100)

print("Survival rate berdasarkan sex:")
print(df.groupby('sex')['survived'].mean() * 100)

print("Survival rate berdasarkan alone:")
print(df.groupby('alone')['survived'].mean() * 100)

# Insight penting:
# - Survival rate perempuan jauh lebih tinggi dibanding laki-laki.
# - Survival rate penumpang First Class lebih tinggi dibanding Second dan Third.
# - Penumpang yang tidak sendirian memiliki survival rate yang berbeda
#   dibanding penumpang yang sendirian.
# - Embarked perlu dianalisis bersama fitur lain karena jumlah penumpang
#   tiap pelabuhan tidak sama.


# ============================================================
# 15. FINAL INSIGHT
# ============================================================

print("""
FINAL INSIGHT TITANIC EDA:

1. Dataset Titanic memiliki 891 baris dan 15 kolom.
2. Target utama adalah survived, dengan nilai:
   0 = tidak selamat
   1 = selamat

3. Jumlah penumpang yang tidak selamat lebih banyak dibanding yang selamat.
   Sekitar 61% tidak selamat dan 38% selamat.

4. Missing value paling besar terdapat pada kolom deck.
   Kolom age juga memiliki missing value yang perlu diperhatikan.

5. Penumpang pria jauh lebih banyak tidak selamat dibanding wanita.
   Ini menunjukkan sex adalah fitur yang sangat penting.

6. Penumpang First Class memiliki survival rate lebih tinggi
   dibanding Second dan Third Class.

7. Fare memiliki outlier dan distribusinya tidak normal.
   Penumpang dengan fare lebih tinggi cenderung memiliki peluang selamat
   lebih besar, kemungkinan karena berkaitan dengan class.

8. Banyak penumpang berasal dari embarked S,
   sehingga jumlah tidak selamat dari embarked S juga terlihat paling besar.

9. Banyak fitur penting masih berbentuk kategorikal,
   sehingga jika lanjut ke machine learning perlu dilakukan encoding.

10. Dataset Titanic cocok untuk latihan EDA karena memiliki:
    - fitur numerik
    - fitur kategorikal
    - missing value
    - target klasifikasi
    - pola survival yang bisa dianalisis
""")