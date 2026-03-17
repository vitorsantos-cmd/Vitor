from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from .config import EngineConfig
from .engine import FaceEngine


def _build_engine(db_path: Path, threshold: float) -> FaceEngine:
    config = EngineConfig(database_path=db_path, recognition_threshold=threshold)
    return FaceEngine(config)


def _load_image_as_bgr(uploaded_file) -> np.ndarray:
    data = np.frombuffer(uploaded_file.getvalue(), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Arquivo de imagem inválido")
    return image


def run() -> None:
    st.set_page_config(page_title="FaceID Pro Visual", page_icon="🧠", layout="wide")
    st.title("🧠 FaceID Pro — Reconhecimento Facial Visual")
    st.caption("Cadastro e identificação de rostos por interface gráfica.")

    with st.sidebar:
        st.header("Configurações")
        db_path = Path(st.text_input("Banco de embeddings", value="data/face_db.json"))
        threshold = st.slider("Threshold de reconhecimento", 0.0, 1.0, 0.45, 0.01)

    engine = _build_engine(db_path=db_path, threshold=threshold)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Cadastro (enroll)")
        person_id = st.text_input("Nome/ID da pessoa", placeholder="ex.: vitor")
        enroll_file = st.file_uploader(
            "Envie uma foto para cadastro", type=["jpg", "jpeg", "png"], key="enroll_upload"
        )

        if st.button("Cadastrar rosto", use_container_width=True):
            if not person_id.strip():
                st.error("Informe um Nome/ID antes de cadastrar.")
            elif enroll_file is None:
                st.error("Envie uma imagem para cadastro.")
            else:
                try:
                    frame = _load_image_as_bgr(enroll_file)
                    total = engine.enroll_from_frame(person_id=person_id.strip(), frame=frame, source=enroll_file.name)
                    st.success(f"Cadastro concluído: {person_id} ({total} rosto(s) detectado(s)).")
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Falha no cadastro: {exc}")

    with col2:
        st.subheader("Identificação")
        identify_file = st.file_uploader(
            "Envie uma foto para identificar", type=["jpg", "jpeg", "png"], key="identify_upload"
        )

        if identify_file is not None:
            try:
                frame = _load_image_as_bgr(identify_file)
                matches = engine.identify(frame)
                annotated = engine.annotate_frame(frame.copy(), matches)
                st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption="Resultado", use_container_width=True)

                if matches:
                    st.markdown("**Detecções:**")
                    for idx, item in enumerate(matches, start=1):
                        st.write(f"{idx}. {item.label} — score: {item.confidence:.3f} — box: {item.box}")
                else:
                    st.info("Nenhum rosto detectado na imagem.")
            except Exception as exc:  # noqa: BLE001
                st.error(f"Falha na identificação: {exc}")

    st.divider()
    st.subheader("Modo câmera (snapshot)")
    camera_photo = st.camera_input("Tire uma foto da webcam")
    if camera_photo is not None:
        temp_name = camera_photo.name or "camera_capture.jpg"
        frame = _load_image_as_bgr(camera_photo)
        matches = engine.identify(frame)
        annotated = engine.annotate_frame(frame.copy(), matches)
        st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption=f"Captura: {temp_name}", use_container_width=True)


if __name__ == "__main__":
    run()
