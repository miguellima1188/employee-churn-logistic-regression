# 🎯 Semana 5: Classificação com Regressão Logística (People Analytics)

Nesta etapa do projeto, transicionamos de modelos de previsão de valores (Regressão Linear) para modelos de **Previsão de Eventos** (Classificação Binária). O foco foi aplicar a **Regressão Logística** em um cenário de RH para identificar funcionários com risco de demissão (Churn).

---

## 💼 O Desafio de Negócio
O departamento de Recursos Humanos deseja agir preventivamente para reter talentos.
* **Pergunta:** "Qual a probabilidade deste funcionário pedir demissão baseando-se em sua Satisfação?"
* **Output Desejado:** Não apenas um "Sim/Não", mas uma **probabilidade (%)** de risco para priorizar intervenções.

---

## 🛠️ Tech Stack & Ferramentas
* **Python 3.8+**
* **Scikit-Learn (`sklearn`):**
    * `LogisticRegression`: Para modelagem da curva sigmoide.
    * `metrics`: Para Matriz de Confusão, Precision, Recall e Accuracy.
* **Seaborn / Matplotlib:** Visualização da fronteira de decisão (Curva S).
* **Pandas:** Manipulação de dados e cálculo de probabilidades.

---

## 🔬 Metodologia: A Curva Sigmoide

Diferente da Regressão Linear (que produz uma reta infinita), utilizamos a **Função Sigmoide** para restringir as previsões entre 0 e 1 (0% a 100%).

$$P(Y=1) = \frac{1}{1 + e^{-z}}$$

### Conceitos Chave Dominados:
1.  **Log-Odds:** Entendemos que coeficientes negativos diminuem a probabilidade do evento (ex: quanto maior a satisfação, menor a chance de sair).
2.  **Threshold (Limiar de Decisão):**
    * O modelo entrega um *score* (ex: 0.78).
    * Nós definimos o corte. Padrão = 0.50, mas ajustável conforme o custo do erro.
3.  **`predict` vs `predict_proba`:**
    * `predict()`: Entrega a decisão final (0 ou 1) usando corte de 50%.
    * `predict_proba()`: Entrega a probabilidade pura, permitindo réguas de negócio personalizadas.

---

## 📊 Avaliação de Performance (Além da Acurácia)

Descobrimos que a **Acurácia** é uma métrica perigosa em dados desbalanceados (ex: fraude, doenças raras). Adotamos a **Matriz de Confusão** para análise profunda.

### O Trade-off: Precision vs. Recall
Aprendemos a ajustar o modelo baseado no custo do erro do negócio:

| Métrica | Definição (Mnemônica) | Quando priorizar? |
| :--- | :--- | :--- |
| **Recall (Sensibilidade)** | **"Rede de Pesca"** | Quando o **Falso Negativo** é perigoso. <br>*(Ex: Doenças contagiosas, Falha em avião).* |
| **Precision (Precisão)** | **"Tiro de Elite"** | Quando o **Falso Positivo** é caro/constrangedor. <br>*(Ex: Filtro de Spam, Acusação de Fraude/Assédio).* |

---

## ⚠️ Lições Aprendidas & Troubleshooting

### 1. O Erro de `Feature Names`
Durante a implementação, enfrentamos o erro `ValueError: The feature names should match those that were passed during fit`.
* **Causa:** Tentamos passar para o `predict` um DataFrame modificado (com colunas extras adicionadas anteriormente).
* **Solução:** Sempre passar para o modelo o conjunto de dados "limpo" (X original) contendo apenas as variáveis usadas no treino.

### 2. A Ilusão da "Zona Segura"
Observamos que a curva sigmoide é assintótica. Mesmo com satisfação máxima (10), o risco nunca é zero absoluto, refletindo a imprevisibilidade do comportamento humano.

---

## 📈 Próximos Passos
O modelo atual usa apenas uma variável (Satisfação). Na próxima etapa (Semana 6), exploraremos algoritmos não-lineares (**Árvores de Decisão**) para lidar com múltiplas variáveis complexas sem necessidade de normalização.