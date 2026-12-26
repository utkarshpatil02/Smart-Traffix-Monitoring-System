"""
Upload & Analyze Page
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import httpx
import streamlit as st

from frontend.utils.data import get_junctions, get_videos


API_URL = os.environ.get("TRAFFIX_API_URL", "http://127.0.0.1:8000").rstrip("/")
API_VIDEOS = f"{API_URL}/api/v1/videos"
API_JUNCTIONS = f"{API_URL}/api/v1/junctions/"
ADD_JUNCTION = -1
PLAYBACK_URL = os.environ.get("TRAFFIX_PLAYBACK_URL", API_URL).rstrip("/")


@st.fragment(run_every=2)
def _poll_video(video_id):
    try:
        response = httpx.get(f"{API_VIDEOS}/{video_id}", timeout=5, trust_env=False)
        response.raise_for_status()
    except httpx.HTTPError:
        st.warning("Waiting for the analysis API to respond.")
        return

    video = response.json()
    if video["status"] in {"done", "failed"}:
        st.session_state.analysis_result = video
        st.rerun()

    fraction = min(1.0, max(0.0, video["processing_progress"]))
    st.progress(fraction, text=f'{video["status"].title()} {video["filename"]} ({fraction:.0%})')


def _show_result(video):
    if video["status"] == "failed":
        st.error("Video analysis failed. Check the API logs for the processing error.")
        return

    summary = video["analysis_summary"]
    st.success(f'Analysis complete for {video["filename"]}.')
    playback = f'{PLAYBACK_URL}/api/v1/videos/{video["id"]}/stream?processed=true'
    st.video(playback)
    st.link_button("Open annotated MP4", playback)
    cols = st.columns(4)
    cols[0].metric("Frames analyzed", summary["total_frames"])
    cols[1].metric("Objects tracked", summary["tracked_objects"])
    cols[2].metric("Violations flagged", summary["violations"])
    cols[3].metric("Near misses flagged", summary["near_misses"])
    if summary["tracked_objects"] == 0:
        st.warning(
            "Processing finished, but the detector produced no tracks. "
            "The zero event counts cannot be used to assess traffic safety for this clip."
        )
    st.caption("Violation and near-miss counts depend on the junction rules and camera view.")


def _create_junction():
    with st.form("new_upload_junction"):
        name = st.text_input("New junction name", max_chars=100).strip()
        location = st.text_input("Location (optional)", max_chars=255).strip()
        submitted = st.form_submit_button("Save junction", type="primary")

    if not submitted:
        return
    if not name:
        st.warning("Enter a name for the new junction.")
        return
    try:
        response = httpx.post(
            API_JUNCTIONS,
            json={"name": name, "location": location or None},
            timeout=10,
            trust_env=False,
        )
        response.raise_for_status()
    except httpx.HTTPStatusError as error:
        if error.response.status_code == 409:
            st.error("A junction with that name already exists. Choose it from the list.")
        else:
            st.error(f"Could not save the junction (HTTP {error.response.status_code}).")
    except httpx.RequestError:
        st.error("Could not reach the analysis API. Check that Traffix API is running.")
    else:
        st.session_state.new_upload_junction_id = response.json()["id"]
        st.rerun()


def show():
    st.markdown("""
    <h1 style="font-size:2rem; font-weight:800; color:#f1f5f9; margin-bottom:0.25rem;">
        📤 Upload & Analyse
    </h1>
    <p style="color:#64748b; margin:0 0 1.5rem; font-size:0.9rem;">
        Upload CCTV footage to run AI detection, violation analysis and near-miss identification.
    </p>
    """, unsafe_allow_html=True)

    junctions_df = get_junctions()

    junction_names = {int(row.id): row.name for row in junctions_df.itertuples()}
    new_id = st.session_state.pop("new_upload_junction_id", None)
    if new_id in junction_names:
        st.session_state.upload_junction_id = new_id
        st.success("Junction saved. Choose a video to analyze for it.")

    st.subheader("Upload New Video")
    junction_id = st.selectbox(
        "Junction",
        [*junction_names, ADD_JUNCTION],
        format_func=lambda option: "Other – add a new junction" if option == ADD_JUNCTION else junction_names[option],
        key="upload_junction_id",
    )

    uploaded = None
    submit = False
    if junction_id == ADD_JUNCTION:
        _create_junction()
    else:
        with st.form("video_analysis"):
            uploaded = st.file_uploader(
                "Drop video file here",
                type=["mp4", "avi", "mov", "mkv"],
                key="video_uploader",
            )
            submit = st.form_submit_button("Analyze video", type="primary")

    if submit:
        if uploaded is None:
            st.warning("Choose a video before starting analysis.")
        else:
            try:
                response = httpx.post(
                    f"{API_VIDEOS}/upload",
                    data={"junction_id": junction_id},
                    files={"file": (uploaded.name, uploaded, uploaded.type)},
                    timeout=httpx.Timeout(120, connect=5),
                    trust_env=False,
                )
                response.raise_for_status()
            except httpx.HTTPStatusError as error:
                st.error(f"Upload rejected by the API (HTTP {error.response.status_code}).")
            except httpx.RequestError:
                st.error("Could not reach the analysis API. Check that Traffix API is running.")
            else:
                st.session_state.analysis_video_id = response.json()["id"]
                st.session_state.pop("analysis_result", None)

    result = st.session_state.get("analysis_result")
    if result:
        _show_result(result)
    elif video_id := st.session_state.get("analysis_video_id"):
        _poll_video(video_id)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("""
    <h2 style="font-size:1.1rem; font-weight:700; color:#94a3b8;
               text-transform:uppercase; letter-spacing:0.08em; margin-bottom:0.75rem;">
        Recently Analysed Videos
    </h2>
    """, unsafe_allow_html=True)

    videos_df = get_videos()
    if not videos_df.empty:
        completed = {
            int(row.id): {"id": int(row.id), "filename": row.filename,
                          "status": row.status, "analysis_summary": row.analysis_summary,
                          "junction": junction_names.get(row.junction_id, "Unknown junction")}
            for row in videos_df.itertuples()
            if row.status == "done" and isinstance(row.analysis_summary, dict)
            and "tracked_objects" in row.analysis_summary
            and int(row.id) != st.session_state.get("analysis_video_id")
        }
        if completed:
            selected = st.selectbox(
                "Replay an annotated video", list(completed), index=None,
                format_func=lambda video_id: (
                    f'{completed[video_id]["filename"]} · {completed[video_id]["junction"]} (#{video_id})'
                ),
            )
            if selected is not None:
                _show_result(completed[selected])

        videos_df["junction"] = videos_df["junction_id"].map(junction_names)
        videos_df["duration_min"] = (videos_df["duration_seconds"] / 60).round(1)

        status_icons = {"done": "✅", "processing": "⏳", "pending": "⏸️", "failed": "❌"}
        videos_df["Status"] = videos_df["status"].map(lambda s: f"{status_icons.get(s, '?')} {s.title()}")

        display_cols = ["filename", "junction", "Status", "duration_min", "created_at"]
        col_labels = {
            "filename": "File", "junction": "Junction",
            "Status": "Status", "duration_min": "Duration (min)", "created_at": "Uploaded At"
        }
        st.dataframe(
            videos_df[display_cols].rename(columns=col_labels),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No videos analysed yet. Upload a video above to get started.")
