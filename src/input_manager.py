import cv2

STEP_POS  = -2.0  # mm par appui (position)
STEP_SIZE = 2.0   # mm par appui (rayon)
MIN_SIZE  = 1.0   # rayon minimum en mm

SELECTED_COLOR_OUTLINE = (0, 0, 255)   # rouge — cercle sélectionné
DEFAULT_COLOR_OUTLINE  = None          # None = même couleur que le fill

# Dernière frame capturée, utilisée pour lire le pixel au clic
_last_frame = None


def set_last_frame(frame):
    """
    Mémoriser la frame courante pour pouvoir lire la couleur au clic.
    Appeler chaque frame depuis main.py avec la frame brute (avant dessin).
    """
    global _last_frame
    _last_frame = frame


# ── Cercle ───────────────────────────────────────────────────────────────────

class Circle:
    """Données d'un cercle primitif dans l'espace du visage."""

    def __init__(self, center=None, radius=20.0, color=(180, 210, 230)):
        self.center = list(center) if center else [0.0, 0.0, 0.0]
        self.radius = radius
        self.color  = color


# ── Gestionnaire de cercles ──────────────────────────────────────────────────

class CircleManager:
    """
    Gère une liste de cercles primitifs.
    Un seul cercle est sélectionné à la fois et modifiable via les touches.

    Contrôles :
        C            spawner un nouveau cercle (sélectionné automatiquement)
        X / V        naviguer entre les cercles
        Z / S        monter / descendre    (axe Y)
        Q / D        gauche / droite       (axe X)
        A / E        dans / hors du visage (axe Z)
        R / F        augmenter / diminuer le rayon
    """

    def __init__(self):
        self.circles  = []    # liste de Circle
        self.selected = -1    # index du cercle sélectionné (-1 = aucun)

# ── Accès ────────────────────────────────────────────────────────────────

    @property
    def current(self):
        """Retourne le cercle sélectionné, ou None si aucun."""
        if self.selected == -1:
            return None
        return self.circles[self.selected]

    @property
    def count(self):
        return len(self.circles)

    # ── Actions ──────────────────────────────────────────────────────────────

    def spawn(self):
        """Crée un nouveau cercle au centre du nez et le sélectionne."""
        c = Circle()
        self.circles.append(c)
        self.selected = len(self.circles) - 1

    def select_next(self):
        if self.count == 0:
            return
        self.selected = (self.selected + 1) % self.count

    def select_prev(self):
        if self.count == 0:
            return
        self.selected = (self.selected - 1) % self.count

    def set_color(self, color):
        """Applique la couleur au cercle sélectionné."""
        if self.current:
            self.current.color = color

    # ── Touches ──────────────────────────────────────────────────────────────

    def handle_key(self, key):
        """
        Appeler chaque frame avec le résultat de cv2.waitKey().
        Retourne True si une touche a été consommée, False sinon.
        """
        if key == ord('c'):
            self.spawn()
            return True

        # Navigation entre cercles (touches flèches OpenCV)
        if key == ord('x'):   # flèche gauche
            self.select_prev()
            return True
        if key == ord('v'):   # flèche droite
            self.select_next()
            return True

        # Modification du cercle sélectionné
        c = self.current
        if c is None:
            return False

        if   key == ord('z'): c.center[1] -= STEP_POS
        elif key == ord('s'): c.center[1] += STEP_POS
        elif key == ord('q'): c.center[0] -= STEP_POS
        elif key == ord('d'): c.center[0] += STEP_POS
        elif key == ord('a'): c.center[2] -= STEP_POS
        elif key == ord('e'): c.center[2] += STEP_POS
        elif key == ord('r'): c.radius += STEP_SIZE
        elif key == ord('f'): c.radius = max(MIN_SIZE, c.radius - STEP_SIZE)
        else: return False
        return True

    # ── UI ───────────────────────────────────────────────────────────────────

    def outline_for(self, index):
        """
        Retourne la couleur d'outline pour un cercle donné.
        Rouge si sélectionné, None sinon (= même couleur que le fill).
        """
        if index == self.selected:
            return SELECTED_COLOR_OUTLINE
        return DEFAULT_COLOR_OUTLINE

    def info_text(self):
        c = self.current
        if c is None:
            return "Aucun cercle — appuie sur C pour en créer un"
        x, y, z = c.center
        b, g, r  = c.color
        return (f"cercle {self.selected + 1}/{self.count}  "
                f"pos ({x:+.0f}, {y:+.0f}, {z:+.0f}) mm  "
                f"rayon {c.radius:.0f} mm  "
                f"BGR ({b}, {g}, {r})")


# ── Color picker ─────────────────────────────────────────────────────────────

def on_click(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN and _last_frame is not None:
        b, g, r = _last_frame[y, x]
        param.set_color((int(b), int(g), int(r)))

def register_mouse_callback(manager):
    cv2.namedWindow("Output - Face AR")
    cv2.setMouseCallback("Output - Face AR", on_click, param=manager)