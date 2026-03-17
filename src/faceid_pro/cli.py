from __future__ import annotations

from pathlib import Path

import cv2
import typer
from rich import print

from .config import EngineConfig
from .engine import FaceEngine

app = typer.Typer(help="FaceID Pro: reconhecimento facial profissional com OpenCV DNN")


def _engine(db: Path, threshold: float, camera: int) -> FaceEngine:
    config = EngineConfig(database_path=db, recognition_threshold=threshold, camera_index=camera)
    return FaceEngine(config)


@app.command("enroll")
def enroll(
    person_id: str = typer.Argument(..., help="Identificador da pessoa"),
    image: Path = typer.Argument(..., exists=True, file_okay=True, dir_okay=False),
    db: Path = typer.Option(Path("data/face_db.json"), help="Arquivo de banco vetorial"),
    threshold: float = typer.Option(0.45, min=0.0, max=1.0),
) -> None:
    """Cadastra uma pessoa a partir de uma imagem (com 1+ rostos)."""
    engine = _engine(db=db, threshold=threshold, camera=0)
    total = engine.enroll_from_image(person_id=person_id, image_path=image)
    print(f"[green]Cadastro concluído:[/green] {person_id} com {total} rosto(s)")


@app.command("identify-image")
def identify_image(
    image: Path = typer.Argument(..., exists=True, file_okay=True, dir_okay=False),
    db: Path = typer.Option(Path("data/face_db.json"), help="Arquivo de banco vetorial"),
    threshold: float = typer.Option(0.45, min=0.0, max=1.0),
    out: Path | None = typer.Option(None, help="Salvar imagem anotada"),
) -> None:
    """Reconhece rostos em uma imagem estática."""
    engine = _engine(db=db, threshold=threshold, camera=0)
    frame = cv2.imread(str(image))
    if frame is None:
        raise typer.BadParameter(f"Não foi possível abrir {image}")

    matches = engine.identify(frame)
    for idx, item in enumerate(matches, start=1):
        print(f"[{idx}] {item.label} score={item.confidence:.3f} box={item.box}")

    annotated = engine.annotate_frame(frame, matches)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), annotated)
        print(f"[cyan]Imagem anotada salva em[/cyan] {out}")


@app.command("run-camera")
def run_camera(
    db: Path = typer.Option(Path("data/face_db.json"), help="Arquivo de banco vetorial"),
    threshold: float = typer.Option(0.45, min=0.0, max=1.0),
    camera: int = typer.Option(0, help="Índice da webcam"),
) -> None:
    """Executa reconhecimento em tempo real via webcam."""
    engine = _engine(db=db, threshold=threshold, camera=camera)
    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        raise RuntimeError(f"Não foi possível abrir webcam {camera}")

    print("[yellow]Pressione Q para sair[/yellow]")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        matches = engine.identify(frame)
        view = engine.annotate_frame(frame, matches)
        cv2.imshow("FaceID Pro", view)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    app()
