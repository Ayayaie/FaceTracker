import cv2
import numpy as np
from face import project_points


def make_circle_3d(center, radius, segments=40):
    """
    Construit un anneau de points 3D à plat dans l'espace du visage (plan XY)
    center : [0,0,0] = bout du nez
    """
    angles = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    return np.array([
        [center[0] + radius * np.cos(a),
         center[1] + radius * np.sin(a),
         center[2]]
        for a in angles
    ], dtype=np.float64)

def draw_circle(frame, rvec, tvec, cam_matrix, dist_coeffs,
                center, radius,
                color=(180, 210, 230), outline_color=(120, 160, 180),
                filled=True, outline_thickness=2, segments=40):
    """
    Projette et dessine un cercle dans l'espace du visage sur la frame
    Paramètres
    ----------
    center        : [x, y, z] en mm dans l'espace du visage (bout du nez = [0,0,0])
    radius        : rayon en mm
    color         : couleur de remplissage BGR
    filled        : remplissage activé ou non
    thickness     : épaisseur du contour en pixels
    segments      : résolution du polygone
    """
    pts_3d = make_circle_3d(center, radius, segments)
    pts_2d = project_points(pts_3d, rvec, tvec, cam_matrix, dist_coeffs)

    if filled:
        cv2.fillPoly(frame, [pts_2d], color=color)
    cv2.polylines(frame, [pts_2d], isClosed=True,
                  color=outline_color, thickness=outline_thickness)
