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


## Preciso criar uma pasta para cada etapa?

**Não.** As etapas (cadastro, identificação, câmera) são telas/ações da interface, **não pastas**.

No Explorer, normalmente você só precisa garantir estas pastas no projeto:

- `src/faceid_pro/` → código-fonte do sistema
- `data/` → onde o banco `face_db.json` será salvo
- `models/` → onde os modelos ONNX serão baixados automaticamente
- `outputs/` → opcional, para imagens anotadas exportadas

Se elas não existirem, o app cria `data/` e `models/` automaticamente quando necessário.

### Estrutura recomendada no Explorer

```text
SeuProjeto/
  src/
    faceid_pro/
      visual_app.py
      engine.py
      database.py
      models.py
      config.py
      cli.py
      launcher.py
  data/
    face_db.json
  models/
    face_detection_yunet_2023mar.onnx
    face_recognition_sface_2021dec.onnx
  outputs/
  README.md
  pyproject.toml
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
