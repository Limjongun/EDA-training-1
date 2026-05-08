# EDA-training-1
exploratory data analyst , preparation and visualize data 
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
