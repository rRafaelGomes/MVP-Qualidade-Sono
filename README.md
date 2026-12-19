# MVP – Previsão de qualidade do sono com Machine Learning

Projeto da disciplina **Engenharia de Software para Sistemas Inteligentes**.

Treina modelos clássicos de classificação (KNN, Árvore, Naive Bayes e SVM) com o *Sleep Health and Lifestyle Dataset* para prever se uma pessoa tem **boa qualidade de sono** (nota ≥ 8), e serve o melhor modelo em uma aplicação full stack simples (Flask + HTML/JS), com teste automatizado de desempenho (PyTest).

## Estrutura

```
notebook/mvp_qualidade_sono.ipynb   # relatório + treino do modelo (Google Colab)
app/
  app.py                  # back-end Flask (carrega o modelo e expõe /predict)
  templates/index.html    # front-end (formulário + exibição do resultado)
  model/                  # modelo exportado (.joblib) e metadados
  tests/                  # PyTest: desempenho do modelo e API
  requirements.txt
data/Sleep_health_and_lifestyle_dataset.csv   # dataset (o notebook o carrega por URL)
```

## Configuração antes de entregar

No notebook, na célula de configuração, troque `SEU_USUARIO` e `SEU_REPOSITORIO` em `DATA_URL` pelo caminho do seu repositório público no GitHub. O dataset é carregado por essa URL (versão *raw*), e a cópia local só é usada se a URL falhar.

## 1. Notebook (Google Colab)

1. Abra `notebook/mvp_qualidade_sono.ipynb` no Colab.
2. Menu *Ambiente de execução → Executar tudo*. O dataset é carregado por URL, sem outra configuração.
3. O notebook exporta `artefatos/modelo_sono.joblib`, `conjunto_teste.csv` e `metadados.json`.

> Para usar um modelo treinado no Colab na aplicação, copie `modelo_sono.joblib` para `app/model/` e `conjunto_teste.csv` para `app/tests/data/`. As versões do scikit-learn do Colab e do `requirements.txt` devem ser compatíveis.

## 2. Aplicação full stack

```bash
cd app
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Acesse http://127.0.0.1:5000, preencha o formulário e clique em **Classificar**.

API: `POST /predict` (JSON com os 9 atributos) → `{"predicted_class", "label", "probability"}`.

## 3. Testes (PyTest)

```bash
cd app
pytest
```

- `tests/test_model.py` garante **acurácia ≥ 0,85** e **F1 ≥ 0,85** no conjunto de teste. Se o arquivo do modelo for substituído por um pior, o teste falha. É possível testar outro modelo com `MODEL_PATH=caminho/outro.joblib pytest`.
- `tests/test_api.py` testa a integração modelo + back-end e a validação das entradas.

## Aviso

Projeto acadêmico. O dataset é pequeno e provavelmente simulado; o modelo não substitui avaliação profissional.
