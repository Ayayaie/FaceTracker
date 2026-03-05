import cv2
import mediapipe as mp

from camera        import open_camera, get_camera_matrix
from face          import get_face_pose, draw_debug_axes
from primitives    import draw_circle
from input_manager import CircleManager, register_mouse_callback, set_last_frame

# ── MediaPipe ────────────────────────────────────────────────────────────────
mp_face_mesh = mp.solutions.face_mesh
mp_drawing   = mp.solutions.drawing_utils
mp_styles    = mp.solutions.drawing_styles

# ── Camera ───────────────────────────────────────────────────────────────────
cap, W, H      = open_camera(index=1)
cam_matrix, dist_coeffs = get_camera_matrix(W, H)
current_color = (180, 210, 230)

# ── Gestionnaire de cercles ──────────────────────────────────────────────────
manager = CircleManager()
register_mouse_callback(manager)

print("Controles:")
print("C              spawner un cercle")
print("Flèches        changer de cercle sélectionné")
print("Z/S  Q/D  A/E  déplacer le cercle")
print("R/F            changer le rayon")
print("Clic souris    échantillonner une couleur")
print("ESC            quitter")

# ── Main loop ────────────────────────────────────────────────────────────────
with mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as face_mesh:

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Mémorise la frame pour le color picker au clic
        set_last_frame(frame)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)

        output = frame.copy()
        debug = frame.copy()

        if results.multi_face_landmarks:
            lm = results.multi_face_landmarks[0].landmark

            # ── Debug window ─────────────────────────────────────────────────
            mp_drawing.draw_landmarks(
                debug, results.multi_face_landmarks[0],
                mp_face_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_styles.get_default_face_mesh_tesselation_style()
            )
            mp_drawing.draw_landmarks(
                debug, results.multi_face_landmarks[0],
                mp_face_mesh.FACEMESH_CONTOURS,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_styles.get_default_face_mesh_contours_style()
            )

            # ── Head pose ────────────────────────────────────────────────────
            rvec, tvec = get_face_pose(lm, W, H, cam_matrix, dist_coeffs)

            if rvec is not None:
                draw_debug_axes(debug, lm, W, H, rvec, tvec, cam_matrix, dist_coeffs)
                
                # Dessine tous les cercles
                for i, circle in enumerate(manager.circles):
                    outline = manager.outline_for(i)
                    draw_circle(
                        output, rvec, tvec, cam_matrix, dist_coeffs,
                        center=circle.center,
                        radius=circle.radius,
                        color=circle.color,
                        outline_color=outline if outline else circle.color,
                        outline_thickness=3 if outline else 1
                    )

                cv2.putText(debug, "Face tracked", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 0), 2)
        else:
            cv2.putText(debug, "No face", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 200), 2)
        
        # Texte d'état en bas
        cv2.putText(debug, manager.info_text(), (10, H - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        cv2.imshow("Debug - Face Mesh", debug)
        cv2.imshow("Output - Face AR",  output)

        # ── Input ────────────────────────────────────────────────────────────
        key = cv2.waitKey(1) 
        if key % 256 == 27:   # ESC
            break
        
        manager.handle_key(key)

cap.release()
cv2.destroyAllWindows()