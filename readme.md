# 🚢 Titanic — Previsão de Sobrevivência

Aplicação de Machine Learning que prevê se um passageiro **sobreviveria ou não** ao naufrágio do Titanic com base em seu perfil.

## 📌 Sobre o Projeto

Projeto desenvolvido para a disciplina de **Data Science**, utilizando o clássico dataset do Titanic.

## 🤖 Modelo Utilizado

- **Algoritmo:** Random Forest Classifier
- **Target:** Survived (0 = Não sobreviveu, 1 = Sobreviveu)
- **Features:** Pclass, Sex, Age, SibSp, Fare

## 🗂️ Estrutura

```
projeto_titanic/
├── train.py         # Treinamento do modelo
├── app.py           # Interface Streamlit
├── modelo.pkl       # Modelo salvo
├── dataset.csv      # Dataset do Titanic
└── requirements.txt
```

## ▶️ Como Executar

1. Instale as dependências:
```bash
pip install -r requirements.txt
```

2. Treine o modelo:
```bash
python train.py
```

3. Rode o app:
```bash
streamlit run app.py
```

## 🛠️ Tecnologias

- Python 3.9+
- Streamlit
- Scikit-Learn
- Joblib
- Pandas

## 📊 Pré-processamento

- Conversão de `Sex` (male→0, female→1)
- Preenchimento de `Age` e `Fare` ausentes com a mediana
- Seleção das features mais relevantes para a previsão

## 👥 Autoras
- Elis Jasper
- Maria Eduarda Zabel