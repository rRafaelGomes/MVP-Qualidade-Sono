"""Back-end Flask: carrega o modelo de ML e expõe a predição para o front-end."""
import os
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(os.environ.get("MODEL_PATH", BASE_DIR / "model" / "modelo_sono.joblib"))

# Atributos esperados (na ordem do treino), com tipo e valores válidos.
# kind: "choice" (lista fechada), "int" ou "float" (faixa numérica).
FIELDS = {
    "gender": {"label": "Gênero", "kind": "choice",
               "options": {"Male": "Masculino", "Female": "Feminino"}},
    "occupation": {"label": "Ocupação", "kind": "choice",
                   "options": {"Nurse": "Enfermeiro(a)", "Doctor": "Médico(a)", "Engineer": "Engenheiro(a)",
                               "Lawyer": "Advogado(a)", "Teacher": "Professor(a)", "Accountant": "Contador(a)",
                               "Salesperson": "Vendedor(a)", "Other": "Outra"}},
    "bmi_category": {"label": "Categoria de IMC", "kind": "choice",
                     "options": {"Normal": "Normal", "Overweight": "Sobrepeso", "Obese": "Obesidade"}},
    "age": {"label": "Idade (anos)", "kind": "int", "min": 10, "max": 100},
    "sleep_duration": {"label": "Horas de sono por dia", "kind": "float", "min": 2, "max": 14},
    "physical_activity": {"label": "Atividade física (minutos por dia)", "kind": "int", "min": 0, "max": 300},
    "stress_level": {"label": "Nível de estresse (1 a 10)", "kind": "int", "min": 1, "max": 10},
    "systolic_bp": {"label": "Pressão sistólica (mm Hg)", "kind": "int", "min": 70, "max": 250},
    "diastolic_bp": {"label": "Pressão diastólica (mm Hg)", "kind": "int", "min": 40, "max": 150},
}
CLASS_LABELS = {
    0: "Qualidade de sono regular ou baixa (classe 0)",
    1: "Boa qualidade de sono (classe 1)",
}


def load_model(path=MODEL_PATH):
    """Carrega o pipeline (pré-processamento + classificador) exportado pelo notebook."""
    return joblib.load(path)


def validate_payload(payload):
    """Valida e converte a entrada. Retorna (valores, erros)."""
    values, errors = {}, []
    if not isinstance(payload, dict):
        return values, ["O corpo da requisição deve ser um objeto JSON."]
    for name, rule in FIELDS.items():
        raw = payload.get(name)
        if raw is None or str(raw).strip() == "":
            errors.append(f"Campo obrigatório ausente: {name}")
            continue
        if rule["kind"] == "choice":
            if raw not in rule["options"]:
                errors.append(f"Valor inválido em {name}: use um de {list(rule['options'])}")
            else:
                values[name] = raw
            continue
        try:
            number = float(str(raw).replace(",", "."))
        except ValueError:
            errors.append(f"Valor inválido em {name}: deve ser numérico")
            continue
        if rule["kind"] == "int" and number != int(number):
            errors.append(f"Valor inválido em {name}: deve ser inteiro")
        elif not rule["min"] <= number <= rule["max"]:
            errors.append(f"Valor fora da faixa em {name}: use entre {rule['min']} e {rule['max']}")
        else:
            values[name] = int(number) if rule["kind"] == "int" else number
    return values, errors


def predict(model, values):
    """Executa a predição para uma única pessoa."""
    frame = pd.DataFrame([values], columns=list(FIELDS))
    predicted_class = int(model.predict(frame)[0])
    probability = float(model.predict_proba(frame)[0][predicted_class])
    return predicted_class, probability


def create_app(model=None):
    app = Flask(__name__)
    app.config["MODEL"] = model if model is not None else load_model()

    @app.get("/")
    def index():
        return render_template("index.html", fields=FIELDS)

    @app.get("/health")
    def health():
        return jsonify(status="ok")

    @app.post("/predict")
    def predict_route():
        values, errors = validate_payload(request.get_json(silent=True))
        if errors:
            return jsonify(errors=errors), 400
        predicted_class, probability = predict(app.config["MODEL"], values)
        return jsonify(
            predicted_class=predicted_class,
            label=CLASS_LABELS[predicted_class],
            probability=round(probability, 4),
        )

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=5000, debug=False)
