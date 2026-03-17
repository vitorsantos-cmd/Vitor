# FaceID Pro

Sistema de reconhecimento facial com foco em experiência **visual** (UI), mantendo pipeline profissional:

- **Detecção:** YuNet (OpenCV Zoo, ONNX)
- **Embeddings faciais:** SFace (OpenCV Zoo, ONNX)
- **Matching:** similaridade cosseno em banco vetorial local (JSON)
- **Interface:** Streamlit com cadastro, identificação por upload e captura da webcam

## O que mudou

Agora você consegue operar tudo por uma interface web visual, sem precisar usar comandos de terminal para o fluxo principal.

## Instalação

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

## Executar interface visual

```bash
faceid-visual
```

ou diretamente:

```bash
python -m streamlit run src/faceid_pro/visual_app.py
```

## Recursos da UI

- **Cadastro (Enroll):** faz upload da foto e registra a pessoa no banco vetorial.
- **Identificação por imagem:** envia uma foto, recebe bounding boxes, label e score.
- **Captura de webcam (snapshot):** tira uma foto e identifica automaticamente.
- **Sidebar com parâmetros:** caminho do banco e threshold de reconhecimento.

## CLI (opcional)

A CLI continua disponível para automações:

```bash
faceid enroll "vitor" ./samples/vitor_01.jpg
faceid identify-image ./samples/grupo.jpg --out ./outputs/grupo_annotated.jpg
faceid run-camera --camera 0
```

## Estrutura

```text
src/faceid_pro/
  config.py      # parâmetros do motor
  models.py      # download/cache de modelos
  database.py    # banco vetorial local
  engine.py      # pipeline de detecção/embedding/matching
  cli.py         # comandos de linha de comando
  visual_app.py  # interface visual Streamlit
  launcher.py    # comando para subir UI
```

## Observações de produção

- O threshold de reconhecimento precisa calibragem por ambiente e dataset.
- Para cenário enterprise, troque JSON por FAISS/pgvector + trilha de auditoria.
- Em produção, coloque autenticação na UI e criptografia de dados sensíveis.
