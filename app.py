import streamlit as st
import pandas as pd
import joblib

# Configuração da página
st.set_page_config(page_title="Titanic Predictor", page_icon="🚢")

# Título da aplicação
st.title("🚢 Previsão de Sobrevivência - Titanic")
st.write("Preencha os dados abaixo para prever se um passageiro sobreviveria ao naufrágio do Titanic.")

# Carregar o modelo treinado
try:
    model = joblib.load('modelo.pkl')
except FileNotFoundError:
    st.error("Erro: O arquivo 'modelo.pkl' não foi encontrado. Execute 'train.py' primeiro.")
    st.stop()

# Campos de entrada de dados
col1, col2 = st.columns(2)

with col1:
    pclass = st.selectbox("Classe do Navio (Pclass)", options=[1, 2, 3], help="1 = Primeira Classe, 3 = Terceira Classe")
    sex = st.radio("Sexo", options=["Masculino", "Feminino"])
    age = st.number_input("Idade", min_value=0.0, max_value=100.0, value=30.0, step=1.0)

with col2:
    sibsp = st.number_input("Número de irmãos/cônjuges a bordo", min_value=0, max_value=10, value=0, step=1)
    fare = st.number_input("Tarifa paga (Fare)", min_value=0.0, max_value=600.0, value=32.0, step=1.0)

# Converter a entrada do usuário para o mesmo formato que o modelo foi treinado
sex_numeric = 0 if sex == "Masculino" else 1

# Botão para realizar a previsão
if st.button("🔮 Prever Destino", use_container_width=True):
    # Criar um DataFrame com a entrada do usuário
    input_data = pd.DataFrame({
        'Pclass': [pclass],
        'Sex': [sex_numeric],
        'Age': [age],
        'SibSp': [sibsp],
        'Fare': [fare]
    })
    
    # Fazer a previsão (0 = Morreu, 1 = Sobreviveu)
    prediction = model.predict(input_data)[0]
    
    # Pegar a probabilidade da previsão
    probabilities = model.predict_proba(input_data)[0]
    confidence = probabilities[prediction] * 100

    # Exibir o resultado de forma amigável
    st.markdown("---")
    if prediction == 1:
        st.success(f"🎉 O passageiro **SOBREVIVERIA**! (Confiança: {confidence:.1f}%)")
        st.balloons()
    else:
        st.error(f"💀 O passageiro **NÃO SOBREVIVERIA**. (Confiança: {confidence:.1f}%)")
        
    st.caption("Aviso: Esta é apenas uma previsão baseada em Machine Learning usando dados históricos.")