# FaceID Pro

Sistema de reconhecimento facial **profissional** com pipeline moderna:

- **Detecção:** YuNet (OpenCV Zoo, ONNX)
- **Embeddings faciais:** SFace (OpenCV Zoo, ONNX)
- **Matching:** similaridade cosseno em banco vetorial local (JSON)
- **Inferência em tempo real:** webcam com overlay visual

## Diferenciais

- Arquitetura modular pronta para evoluir para API/serviço.
- Download automático dos modelos na primeira execução.
- CLI produtiva para cadastro e reconhecimento em lote ou ao vivo.
- Fácil de integrar com bancos reais (Postgres, Redis, pgvector, Faiss).

## Instalação

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

## Uso rápido

### 1) Cadastrar pessoas

```bash
faceid enroll "vitor" ./samples/vitor_01.jpg
faceid enroll "ana" ./samples/ana_01.jpg
```

### 2) Reconhecer em uma imagem

```bash
faceid identify-image ./samples/grupo.jpg --out ./outputs/grupo_annotated.jpg
```

### 3) Reconhecimento em tempo real

```bash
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
```

## Observações de produção

- O threshold de reconhecimento (`--threshold`) precisa calibragem por ambiente e dataset.
- Para cenários com múltiplas amostras por pessoa, considere centroids por identidade.
- Para auditoria e segurança, versionar embeddings e registrar trilha de inferência.
