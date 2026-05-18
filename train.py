import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib

print("Iniciando o treinamento do modelo...")

# 1. Carregar os dados de treino
df = pd.read_csv('train.csv')

# 2. Pré-processamento
# Selecionando apenas as features que usaremos no Streamlit
features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Fare']
X = df[features].copy()
y = df['Survived']

# Tratando valores nulos (Preenchendo idades vazias com a mediana)
X['Age'] = X['Age'].fillna(X['Age'].median())
X['Fare'] = X['Fare'].fillna(X['Fare'].median())

# Convertendo a variável categórica 'Sex' para numérica (0 = male, 1 = female)
X['Sex'] = X['Sex'].map({'male': 0, 'female': 1})

# 3. Dividir os dados em Treino e Validação (80% treino, 20% validação)
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Treinar o modelo Random Forest
model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=5)
model.fit(X_train, y_train)

# 5. Validar o modelo para verificar a performance
y_pred = model.predict(X_val)
acuracia = accuracy_score(y_val, y_pred)
print(f"Acurácia nos dados de validação: {acuracia * 100:.2f}%")

# 6. Salvar o modelo em um arquivo .pkl
joblib.dump(model, 'modelo.pkl')
print("✅ Modelo treinado e salvo com sucesso como 'modelo.pkl'!")