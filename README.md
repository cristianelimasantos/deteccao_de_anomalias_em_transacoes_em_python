# deteccao_de_anomalias_em_transacoes_em_python
Detecção de fraudes em cartão com Python: dados desbalanceados, XGBoost, ajuste de limiar e SHAP.  

Detecção de Fraudes em Transações de Cartão

Projeto de classificação em base fortemente desbalanceada, em Python (pandas, scikit-learn, XGBoost, SHAP). O objetivo é identificar transações fraudulentas e avaliar os modelos pelas métricas da classe de fraude, não pela acurácia.

Notebook: Projeto_Detecção_Fraudes.ipynb (saídas, tabelas e curvas salvas)
Dados: creditcard.csv, base pública de transações de cartão carregada direto de storage.googleapis.com/download.tensorflow.org/data/creditcard.csv. As variáveis V1 a V28 são componentes anonimizados; Time, Amount e Class (1 = fraude) são as demais colunas.

1. O problema e por que o desbalanceamento muda a avaliação

Fraudes são 0,17% das transações (99,83% normais, 0,17% fraudes, conforme value_counts no notebook).

Isso muda a forma de avaliar porque um modelo que nunca aponta fraude já acerta 99,83% das transações e não detecta nenhuma fraude. A acurácia, nesse cenário, não distingue um modelo útil de um inútil. As métricas usadas são as da classe 1:

Recall: das fraudes reais, quantas o modelo encontrou.
Precisão: dos alertas emitidos, quantos eram fraude.
F1: equilíbrio entre os dois.
Curva Precision-Recall (além da ROC), que é mais sensível ao desempenho na classe rara.  

2. Preparação dos dados
Transformação de Amount: criadas Amount_log (log1p) e Amount_scaled (StandardScaler) para reduzir a assimetria dos valores.
Divisão treino/teste: 70/30, estratificada por Class, com random_state=42. O teste tem 85.443 transações, das quais 148 são fraudes.
Tratamento do desbalanceamento nos modelos: class_weight='balanced' na Random Forest e scale_pos_weight=10 no XGBoost.
Reamostragem explorada: undersampling e SMOTE foram construídos no notebook, mas não alimentaram a comparação final (ver Limitações).
3. Comparação entre os modelos

Métricas da classe de fraude no conjunto de teste (148 fraudes):

Modelo	Precisão	Recall	F1
Regressão Logística (limiar 0,5)	0,87	0,66	0,75
Regressão Logística (limiar 0,3)	0,85	0,71	0,77
Random Forest (class_weight='balanced')	0,84	0,76	0,79
XGBoost (scale_pos_weight=10)	0,94	0,78	0,85

Para a Regressão Logística, o notebook também registra AUC-ROC de 0,93 e a curva Precision-Recall.

Leitura: o XGBoost teve a melhor precisão e o melhor recall ao mesmo tempo, o que se reflete no maior F1. A Random Forest ficou próxima em recall, mas com precisão menor. A Regressão Logística perde fraudes (recall de 0,66 com limiar padrão).

4. Limiar de decisão e SHAP
Limiar

O limiar de 0,3 foi aplicado às probabilidades da Regressão Logística, em vez do corte padrão de 0,5. O efeito foi trocar um pouco de precisão por recall: a precisão foi de 0,87 para 0,85 e o recall de 0,66 para 0,71, com F1 de 0,75 para 0,77. Em fraude, perder uma fraude costuma custar mais do que investigar um alerta falso, e por isso testei um limiar abaixo de 0,5.

Esse limiar foi testado manualmente em um único valor. Ele não foi escolhido por uma varredura de limiares em validação (ver Próximos passos).

SHAP

O SHAP do XGBoost, calculado sobre as 100 primeiras linhas do teste, ranqueou assim as variáveis por média do valor absoluto:

Variável	Média |SHAP|
V4	1,60
V14	1,43
V12	0,52
V10	0,40
V3	0,36
Time	0,32

V4 e V14 dominam a decisão do modelo, com peso muito acima das demais. Como as variáveis são anonimizadas, não dá para atribuir significado de negócio a elas; a conclusão é sobre quais componentes o modelo usa, não sobre o motivo da fraude.


Como reproduzir
bash
pip install pandas numpy scikit-learn xgboost imbalanced-learn shap matplotlib
jupyter notebook Projeto_Detecção_Fraudes.ipynb

