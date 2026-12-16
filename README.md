# Previsão de preços de anúncios do Airbnb no Rio de Janeiro

Projeto de análise de dados e *machine learning* que busca prever o preço da diária de anúncios do Airbnb no Rio de Janeiro, entender o que mais pesa nesse preço e investigar onde os modelos erram.

O trabalho está dividido em cinco notebooks, que devem ser lidos e executados em ordem: da exploração dos dados até a análise de erros do modelo final.

## Resumo dos resultados

O melhor modelo foi o **Gradient Boosting**, com erro absoluto médio (MAE) de cerca de **R$ 277** e erro típico (mediana, MedAE) de cerca de **R$ 105** por diária, avaliado com validação cruzada agrupada por anfitrião.

| Modelo | MAE (R$) | MedAE (R$) | R² |
|---|---|---|---|
| Regressão linear (alvo em log) | 308 | 127 | 0,13 |
| Árvore de decisão | 311 | 120 | 0,35 |
| Floresta aleatória | 292 | 112 | 0,39 |
| Árvores extras | 296 | 114 | 0,38 |
| Gradient Boosting (original) | 277,6 | 104,7 | 0,429 |
| **Gradient Boosting (otimizado)** | **276,7** | **104,7** | **0,433** |
| Floresta aleatória (otimizada) | 282,3 | 110,0 | 0,427 |

*Valores médios nos 5 folds. Os dois Gradient Boosting ficaram praticamente empatados, e o otimizado foi escolhido como alternativa provisória (veja as limitações abaixo).*

Principais achados:

- **O tamanho do imóvel e a localização são o que mais importam**: número de quartos, banheiros, capacidade, latitude e longitude lideram a importância das variáveis.
- **O erro se concentra nos anúncios caros**: acima de R$ 860 por diária o MAE passa de R$ 900, contra menos de R$ 200 nas demais faixas.
- **Os preços mais altos tendem a ser subestimados**, e parte deles pode ser ruído nos dados (preços simbólicos ou de bloqueio de agenda).
- **Joá é o bairro com maior erro** nos três modelos finais, em boa parte por causa da grande variação e da escala dos preços do bairro.
- **Otimizar hiperparâmetros ajudou muito a floresta aleatória e pouco o Gradient Boosting**, que já partia de uma boa configuração.

## Estrutura do repositório

```
.
├── data/
│   ├── listings.csv            # dados brutos (não incluídos, veja abaixo)
│   └── listings_clean.csv      # gerado pelo notebook 02
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_limpeza.ipynb
│   ├── 03_baseline.ipynb
│   ├── 04_modelos.ipynb
│   └── 05_analise_de_erros.ipynb
├── requirements.txt
└── README.md
```

## Os notebooks

| Notebook | O que faz |
|---|---|
| `01_eda` | Exploração dos dados: variável alvo (preço), valores faltantes, *outliers*, variáveis categóricas e correlações. Apenas observa e define as decisões de limpeza. |
| `02_limpeza` | Aplica as decisões da EDA: conversão do preço, remoção de outliers (IQR sobre o log do preço), criação de variáveis (`amenities_len`, `bathrooms`, `bed_per_bedroom`, *flags*) e geração do `listings_clean.csv`. |
| `03_baseline` | Define o protocolo de avaliação (`GroupKFold` por `host_id`) e as métricas, e monta as primeiras referências: baselines simples (média e mediana) e regressão linear, com e sem log no alvo. |
| `04_modelos` | Testa árvore de decisão, floresta aleatória, árvores extras e Gradient Boosting; compara as importâncias das variáveis; otimiza hiperparâmetros com `RandomizedSearchCV`. |
| `05_analise_de_erros` | Analisa os resíduos por tipo de acomodação, bairro e faixa de preço, repete a avaliação com outros sorteios de anfitriões e discute qual modelo escolher. |

## Metodologia

- **Dados:** cerca de 43,9 mil anúncios após a limpeza, com 23 variáveis preditoras (numéricas e categóricas) e o preço como alvo.
- **Validação:** validação cruzada com 5 folds agrupados por anfitrião (`GroupKFold` sobre `host_id`). Assim, anúncios do mesmo anfitrião nunca aparecem juntos no treino e na validação, e a avaliação mede a capacidade de generalizar para anfitriões novos.
- **Alvo em escala logarítmica:** os modelos são treinados no log do preço (`TransformedTargetRegressor`) e as previsões voltam para reais. Isso reduz o peso dos preços extremos.
- **Métricas:** MAE e MedAE (em reais) e R². Como o preço é muito assimétrico, MAE e MedAE pesam mais na decisão que o R².
- **Pré-processamento em pipeline:** imputação pela mediana, padronização e *one-hot encoding*, tudo ajustado apenas com os dados de treino de cada fold para evitar vazamento de informação.

## Como executar

1. Clone o repositório:

   ```bash
   git clone eduzx-afk/airbnb-rio-de-janeiro-data-analisy.git
   cd airbnb-rio-de-janeiro-data-analisy
   ```

2. (Opcional) Crie e ative um ambiente virtual:

   ```bash
   python -m venv .venv
   source .venv/bin/activate      # no Windows: .venv\Scripts\activate
   ```

3. Instale as dependências:

   ```bash
   pip install -r requirements.txt
   ```

4. Coloque o arquivo `listings.csv` na pasta `data/` (veja a seção seguinte).

5. Abra o Jupyter e execute os notebooks **em ordem**, de `01` a `05`:

   ```bash
   jupyter notebook
   ```

   O notebook `02_limpeza` gera o `data/listings_clean.csv`, que é lido pelos notebooks `03`, `04` e `05`.

> Os notebooks assumem que são executados a partir da pasta `notebooks/`, com os dados em `../data/`.

> A otimização de hiperparâmetros (`04_modelos`) e a avaliação com várias sementes (`05_analise_de_erros`) treinam muitos modelos, e a floresta aleatória com `criterion="absolute_error"` é lenta. Essas etapas podem levar bastante tempo.

## Dados

Os dados são anúncios do Airbnb no Rio de Janeiro (`listings.csv`), com 90 colunas originais. O arquivo **não está incluído** neste repositório. Baixe-o na fonte original e salve em `data/listings.csv`.

- **Fonte:** _https://insideairbnb.com/get-the-data/_
- **Dicionário de dados:** [documentação das colunas](https://docs.google.com/spreadsheets/d/1iWCNJcSutYqpULSQHlNyGInUvHg2BoUGoNRIGa6Szc4/edit?gid=1322284596#gid=1322284596) (em inglês)

## Limitações

- A diferença entre os dois Gradient Boosting é muito pequena (menos de R$ 1 no MAE), então eles são, na prática, equivalentes.
- Preços muito altos são subestimados e podem conter ruído, o que limita a qualidade da previsão nessa faixa.
- A variável `amenities_len` só conta as comodidades, sem dizer quais são. Uma codificação por comodidade (*multi-hot*) poderia ajudar.

## Tecnologias

Python, NumPy, Pandas, SciPy, Matplotlib, Scikit-learn e Jupyter.
