"""Streamlit interface. Run from the project folder: streamlit run src/dashboard/app.py"""

from __future__ import annotations

import re
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:  # Streamlit only adds the folder of this file
    sys.path.insert(0, str(ROOT))

from src.dashboard.charts import flow_chart, occupancy_chart, timeline_chart  # noqa: E402
from src.database.store import ReportStore  # noqa: E402
from src.parking.analysis import ParkingAnalysis, Report, summarise  # noqa: E402
from src.parking.occupancy import OccupancyMonitor, OccupancySettings  # noqa: E402
from src.shared.scene import CountingLine, ParkingSpace, Scene, load_scene, save_scene  # noqa: E402
from src.vision.config import DEFAULT_CONFIG, VisionSettings, load_settings, read_section  # noqa: E402
from src.vision.pipeline import VisionPipeline  # noqa: E402
from src.vision.video_source import VideoSource  # noqa: E402
from src.vision.visualizer import VideoExporter, draw_label, draw_lines  # noqa: E402

VIDEO_TYPES = ("mp4", "mov", "avi", "mkv")
VIDEOS, UPLOADS = ROOT / "data" / "raw", ROOT / "outputs" / "uploads"
SCENES, OUTPUTS = ROOT / "configs" / "scenes", ROOT / "outputs"
CANVAS_WIDTH = 900


@st.cache_resource(show_spinner="Chargement du modèle…")
def get_detector(settings: VisionSettings):
    detector = VisionPipeline.create_detector(settings)
    detector.warm_up()
    return detector


@st.cache_resource
def get_store() -> ReportStore:
    return ReportStore(OUTPUTS / "parking.db")


@st.cache_data(show_spinner="Lecture de l'image…", max_entries=8)
def read_image(source: str | int, second: float, modified: float) -> np.ndarray:
    """Return one BGR frame. ``modified`` refreshes the cache if the file changes."""
    with VideoSource(source) as video:
        for frame in video:
            # The first images of a webcam are often dark.
            if frame.timestamp_seconds >= (1.0 if video.is_camera else second):
                break
    return frame.image


def choose_source() -> tuple[str | int, str] | None:
    """Sidebar: return the source and a short name used for its files."""
    st.sidebar.header("Source")
    kind = st.sidebar.radio("Type de source", ["Vidéo du projet", "Importer une vidéo", "Caméra"])
    if kind == "Caméra":
        number = int(st.sidebar.number_input("Numéro de la caméra", 0, 10, 0))
        return number, f"camera{number}"
    if kind == "Importer une vidéo":
        upload = st.sidebar.file_uploader("Fichier vidéo", type=VIDEO_TYPES)
        if upload is None:
            return None
        name = re.sub(r"[^\w.-]", "_", Path(upload.name).name)
        path = UPLOADS / name
        if st.session_state.get("upload_id") != upload.file_id:
            UPLOADS.mkdir(parents=True, exist_ok=True)
            path.write_bytes(upload.getbuffer())
            st.session_state.upload_id = upload.file_id
        return str(path), path.stem
    files = sorted(p for p in VIDEOS.glob("*") if p.suffix.lower().lstrip(".") in VIDEO_TYPES)
    if not files:
        st.sidebar.info("Aucune vidéo dans data/raw.")
        return None
    path = st.sidebar.selectbox("Vidéo", files, format_func=lambda p: p.name)
    return str(path), path.stem


def next_id(prefix: str, used: set[str]) -> str:
    number = 1
    while f"{prefix}{number}" in used:
        number += 1
    return f"{prefix}{number}"


def configuration_page(source: str | int, name: str) -> None:
    """Draw counting lines and parking spaces by clicking on an image."""
    second = 0.0
    if not isinstance(source, int):
        second = st.number_input("Image à la seconde", 0.0, value=0.0, step=1.0,
                                 help="Choisissez un moment où l'entrée et les places sont bien visibles.")
    modified = 0.0 if isinstance(source, int) else Path(source).stat().st_mtime
    image = read_image(source, second, modified)
    height, width = image.shape[:2]
    path = SCENES / f"{name}.json"

    state = st.session_state
    if state.get("scene_name") != name:
        scene = load_scene(path).scaled_to(width, height) if path.is_file() else Scene((width, height))
        state.scene_name, state.scene, state.points, state.saved = name, scene, [], True
    scene: Scene = state.scene

    left, right = st.columns([3, 1])
    with right:
        tool = st.radio("Élément à dessiner", ["Place de parking", "Ligne de comptage"])
        is_space = tool == "Place de parking"
        if state.get("tool") != tool:
            state.tool, state.points = tool, []
        if is_space:
            st.caption("Cliquez sur les **4 coins au sol** de la place, dans l'ordre du contour.")
        else:
            st.caption("Cliquez sur le **début** de la ligne, sur sa **fin**, puis sur un point "
                       "**à l'intérieur du parking**. La flèche indique le sens d'entrée.")
        needed = 4 if is_space else 3
        st.write(f"Points placés : {len(state.points)} / {needed}")
        if st.button("Effacer les points", disabled=not state.points):
            state.points = []
            st.rerun()
        items = [("Place", s.space_id) for s in scene.spaces] + [("Ligne", l.line_id) for l in scene.lines]
        if items:
            chosen = st.selectbox("Élément à supprimer", items, index=None,
                                  format_func=" ".join, placeholder="Choisir…")
            if st.button("Supprimer", disabled=chosen is None):
                state.scene = replace(
                    scene,
                    spaces=tuple(s for s in scene.spaces if ("Place", s.space_id) != chosen),
                    lines=tuple(l for l in scene.lines if ("Ligne", l.line_id) != chosen),
                )
                state.saved = False
                st.rerun()
        st.write(f"**{len(scene.spaces)}** place(s), **{len(scene.lines)}** ligne(s)")
        if st.button("Enregistrer", type="primary", disabled=state.saved):
            save_scene(scene, path)
            state.saved = True
            st.rerun()
        if state.saved:
            st.caption("Configuration enregistrée." if path.is_file() else "Rien à enregistrer.")
        else:
            st.warning("Modifications non enregistrées.")

    canvas = image.copy()
    for space in scene.spaces:
        polygon = np.array(space.polygon, dtype=np.int32)
        cv2.polylines(canvas, [polygon], True, (90, 200, 60), max(2, height // 400))
        x, y = polygon.mean(axis=0)
        draw_label(canvas, space.space_id, x, y, (90, 200, 60))
    draw_lines(canvas, scene.lines)
    for i, (x, y) in enumerate(state.points, 1):
        cv2.circle(canvas, (round(x), round(y)), max(5, height // 150), (0, 0, 255), -1)
        draw_label(canvas, str(i), x + height / 100, y, (255, 255, 255))
    shown = cv2.resize(canvas, (CANVAS_WIDTH, round(height * CANVAS_WIDTH / width)), interpolation=cv2.INTER_AREA)
    with left:
        click = streamlit_image_coordinates(
            cv2.cvtColor(shown, cv2.COLOR_BGR2RGB), key=f"canvas-{name}", image_format="JPEG",
            jpeg_quality=90, cursor="crosshair", width="stretch",
        )
        if state.get("scene_error"):
            st.error(state.pop("scene_error"))
    if click and click["unix_time"] != state.get("last_click"):
        state.last_click = click["unix_time"]
        # The browser may show the image smaller than it was sent.
        state.points = state.points + [
            (click["x"] * width / click["width"], click["y"] * height / click["height"])
        ]
        if len(state.points) == needed:
            points, state.points = tuple(state.points), []
            try:
                if is_space:
                    space_id = next_id("P", {s.space_id for s in scene.spaces})
                    state.scene = replace(scene, spaces=(*scene.spaces, ParkingSpace(space_id, points)))
                else:
                    line_id = next_id("L", {l.line_id for l in scene.lines})
                    state.scene = replace(scene, lines=(*scene.lines, CountingLine(line_id, *points)))
                state.saved = False
            except ValueError:
                state.scene_error = (
                    "Place refusée : cliquez les 4 coins dans l'ordre du contour, sans croiser les côtés."
                    if is_space else
                    "Ligne refusée : le début et la fin doivent être différents, et le troisième point "
                    "doit être à côté de la ligne."
                )
        st.rerun()


def analysis_page(source: str | int, name: str) -> None:
    """Run the analysis and show it live."""
    path = SCENES / f"{name}.json"
    scene = load_scene(path) if path.is_file() else None
    if scene is None or not (scene.lines or scene.spaces):
        st.info("Cette vue n'est pas encore configurée. Ouvrez la page « Configuration » pour dessiner "
                "la ligne d'entrée et les places.")
        return
    if not scene.lines:
        st.warning("Aucune ligne de comptage : les entrées et sorties ne seront pas comptées.")
    if not scene.spaces:
        st.warning("Aucune place dessinée : l'occupation ne sera pas calculée.")

    tracker = st.selectbox("Algorithme de suivi", ["bytetrack", "botsort"],
                           format_func={"bytetrack": "ByteTrack", "botsort": "BoT-SORT"}.get)
    export = st.checkbox("Enregistrer la vidéo annotée", value=True)
    start, stop = st.columns([1, 4])
    started = start.button("Lancer", type="primary")
    stop.button("Arrêter", help="Les résultats obtenus jusque-là sont conservés.")

    if previous := st.session_state.get("last_run"):
        previous["done"].wait(timeout=10)  # an interrupted analysis is being saved
    if started:
        run_analysis(source, name, scene, tracker, export)
    last = st.session_state.get("last_run")
    if last and last.get("name") == name:
        st.success(f"Analyse n° {last['run_id']} enregistrée. Détails dans la page « Statistiques ».")
        show_summary(get_store().load(last["run_id"]))
        video = last["video"]
        if video and Path(video).is_file():
            with open(video, "rb") as file:
                st.download_button("Télécharger la vidéo annotée", file, Path(video).name, "video/mp4")


def run_analysis(source: str | int, name: str, scene: Scene, tracker: str, export: bool) -> None:
    settings = load_settings()
    settings = replace(settings, tracker=replace(settings.tracker, type=tracker))
    detector = get_detector(settings)
    monitor = OccupancyMonitor(scene, read_section(DEFAULT_CONFIG, "occupancy", OccupancySettings))
    output = OUTPUTS / f"{name}_{time.strftime('%Y%m%d_%H%M%S')}.mp4"

    metrics = [column.empty() for column in st.columns(5)]
    progress, picture, log = st.progress(0.0), st.empty(), st.empty()
    messages: list[str] = []
    analysis = processed = exporter = None
    # "Arrêter" interrupts this script while Streamlit already runs the next one.
    # Both share this dictionary, and "done" tells when the results are saved.
    store, last_run = get_store(), {"done": threading.Event()}
    st.session_state.last_run = last_run
    with VideoSource(source) as video:
        try:
            pipeline = VisionPipeline(settings, scene, video.fps, detector)
            analysis = ParkingAnalysis(pipeline, monitor, name)
            exporter = VideoExporter(output, video.fps) if export else None
            shown_at = 0.0
            for frame in video:
                result, snapshot = analysis.process(frame)
                processed = frame.index + 1
                for event in result.new_events:
                    kind = "Entrée" if event.event_type == "entry" else "Sortie"
                    messages.insert(0, f"{event.timestamp_seconds:.1f} s : {kind}, véhicule n° {event.track_id}")
                refresh = time.perf_counter() - shown_at > 0.15  # the browser needs few images
                if exporter or refresh:
                    annotated = analysis.annotate(frame, result, snapshot)
                if exporter:
                    exporter.write(annotated)
                if refresh:
                    shown_at = time.perf_counter()
                    values = (
                        ("Places libres", snapshot.available), ("Places occupées", snapshot.occupied),
                        ("Entrées", result.total_entries), ("Sorties", result.total_exits),
                        ("Images/s", f"{result.processing_fps:.0f}"),
                    )
                    for slot, (label, value) in zip(metrics, values):
                        slot.metric(label, value)
                    small = cv2.resize(annotated, (960, round(960 * annotated.shape[0] / annotated.shape[1])))
                    picture.image(small, channels="BGR", output_format="JPEG")
                    log.caption("  \n".join(messages[:5]) or "Aucune entrée ni sortie pour l'instant.")
                    if video.frame_count:
                        progress.progress(min(1.0, processed / video.frame_count))
        finally:  # also when "Arrêter" interrupts the script
            if exporter:
                exporter.release()
            try:
                if processed:
                    last_run.update(
                        name=name, run_id=store.save(analysis.report()), video=str(output) if exporter else None
                    )
            finally:
                last_run["done"].set()
    for slot in (*metrics, progress, picture, log):
        slot.empty()


def show_summary(report: Report) -> None:
    values = summarise(report)
    rate, duration = values["mean_occupancy_rate"], values["mean_duration_seconds"]
    shown = (
        ("Entrées", values["entries"]),
        ("Sorties", values["exits"]),
        ("Pic occupé", f"{values['peak_occupied']} / {values['capacity']}"),
        ("Taux moyen", "—" if rate is None else f"{rate:.0%}"),
        ("Durée moyenne", "—" if duration is None else f"{duration:.0f} s"),
    )
    for column, (label, value) in zip(st.columns(5), shown):
        column.metric(label, value)
    st.caption(
        f"Durée moyenne calculée sur {values['complete_sessions']} stationnement(s) dont l'arrivée et le "
        "départ ont été filmés. « — » signifie que la valeur ne peut pas être calculée."
    )


def statistics_page() -> None:
    """Show a saved analysis."""
    store = get_store()
    runs = store.runs()
    if not runs:
        st.info("Aucune analyse enregistrée. Lancez une analyse pour voir ses statistiques.")
        return
    run = st.selectbox("Analyse", runs,
                       format_func=lambda r: f"n° {r.run_id} : {r.source}, {r.created_at} ({r.duration_seconds:.0f} s)")
    report = store.load(run.run_id)
    show_summary(report)

    if report.space_ids:
        st.subheader("Occupation du parking")
        st.plotly_chart(occupancy_chart(report))
        st.subheader("Occupation de chaque place")
        st.plotly_chart(timeline_chart(report))
    st.subheader("Entrées et sorties")
    if report.events:
        st.plotly_chart(flow_chart(report))
    else:
        st.write("Aucune entrée ni sortie détectée.")

    events = pd.DataFrame(
        [(e.timestamp_seconds, "Entrée" if e.event_type == "entry" else "Sortie", e.track_id, e.line_id)
         for e in report.events], columns=["Temps (s)", "Événement", "Véhicule", "Ligne"],
    )
    sessions = pd.DataFrame(
        [(s.space_id, s.start_seconds, s.end_seconds, s.duration_seconds,
          "Oui" if s.complete else "Non, durée minimale") for s in report.sessions],
        columns=["Place", "Début (s)", "Fin (s)", "Durée (s)", "Durée complète"],
    )
    for title, table, slug in (("Événements", events, "evenements"), ("Stationnements", sessions, "stationnements")):
        st.subheader(title)
        st.dataframe(table.round(1), hide_index=True)
        # utf-8-sig: accents are shown correctly in Excel.
        st.download_button(f"Exporter en CSV ({title.lower()})", table.to_csv(index=False).encode("utf-8-sig"),
                           f"{report.source}_{slug}.csv", "text/csv")


def main() -> None:
    st.set_page_config(page_title="Smart Parking Monitoring", layout="wide")
    st.title("Smart Parking Monitoring")
    source = choose_source()
    page = st.segmented_control("Page", ["Configuration", "Analyse", "Statistiques"],
                                default="Configuration", label_visibility="collapsed")
    try:
        if page == "Statistiques":
            statistics_page()
        elif source is None:
            st.info("Choisissez une vidéo ou une caméra dans le menu de gauche.")
        elif page == "Analyse":
            analysis_page(*source)
        else:
            configuration_page(*source)
    except (OSError, ValueError) as error:
        st.error(f"Erreur : {error}")


if __name__ == "__main__":
    main()
