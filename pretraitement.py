"""Chaîne de traitement d'image « classique » : trouver la main sans réseau de neurones.

Étapes (chacune est gardée dans un dictionnaire pour les figures du rapport) :
  1. zone d'intérêt (on ne garde que la partie de l'image où on signe)
  2. passage en YCbCr et seuillage de Cb et Cr  -> masque de peau
  3. (option) soustraction d'un fond appris      -> masque de mouvement
  4. filtre médian                                -> enlève le bruit poivre et sel
  5. ouverture puis fermeture morphologiques      -> enlève les petits points, recolle les bords
  6. plus grande composante connexe               -> la main
  7. boîte englobante carrée, niveaux de gris, étirement d'histogramme, 28 x 28
"""
import cv2
import numpy as np

import config


class SeuilsPeau:
    """Intervalles de Cb et Cr considérés comme de la peau."""

    def __init__(self, cb_min=config.CB_MIN, cb_max=config.CB_MAX,
                 cr_min=config.CR_MIN, cr_max=config.CR_MAX):
        self.cb_min, self.cb_max = cb_min, cb_max
        self.cr_min, self.cr_max = cr_min, cr_max

    def __repr__(self):
        return (f"Cb dans [{self.cb_min}, {self.cb_max}], "
                f"Cr dans [{self.cr_min}, {self.cr_max}]")


def extraire_zone(image, zone=config.ZONE):
    """Découpe la zone où l'on signe. Renvoie la zone et la position (x1, y1, x2, y2)."""
    h, w = image.shape[:2]
    x1, y1 = int(zone[0] * w), int(zone[1] * h)
    x2, y2 = int(zone[2] * w), int(zone[3] * h)
    return image[y1:y2, x1:x2], (x1, y1, x2, y2)


def masque_peau(image_bgr, seuils):
    """Masque binaire (0 ou 255) des pixels dont Cb et Cr sont dans les intervalles de peau.

    Attention : OpenCV range les composantes dans l'ordre Y, Cr, Cb.
    """
    ycrcb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb)
    bas = np.array([0, seuils.cr_min, seuils.cb_min], dtype=np.uint8)
    haut = np.array([255, seuils.cr_max, seuils.cb_max], dtype=np.uint8)
    return cv2.inRange(ycrcb, bas, haut)


def calibrer_peau(image_bgr, k=2.5, marge=4):
    """Apprend les seuils de peau sur un petit carré au centre du cadre, où l'utilisateur a
    posé sa paume, puis les sépare du fond.

    1. Peau : médiane +/- k écarts « robustes » (1,4826 x écart absolu médian) de Cb et Cr
       sur le carré central. La médiane n'est pas faussée par un bout de mur dans le carré
       (la moyenne et l'écart-type, eux, l'étaient).
    2. Fond : les bords haut, gauche et droit du cadre sont presque toujours du fond (le bras
       entre par le bas). Ce qui sépare le mieux la peau d'un mur, c'est Cr (la peau est
       plus rouge) : la limite basse de Cr est placée juste au-dessus de la couleur du fond.
    """
    h, w = image_bgr.shape[:2]
    ycrcb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb).astype(float)
    c = max(4, min(h, w) // 10)
    patch = ycrcb[h // 2 - c:h // 2 + c, w // 2 - c:w // 2 + c].reshape(-1, 3)

    def intervalle(v):
        med = float(np.median(v))
        ecart = max(3.0, k * 1.4826 * float(np.median(np.abs(v - med))))
        return int(max(0, med - ecart - marge)), int(min(255, med + ecart + marge)), med

    cb_min, cb_max, _ = intervalle(patch[:, 2])
    cr_min, cr_max, cr_med = intervalle(patch[:, 1])
    b = max(3, min(h, w) // 40)
    bords = np.concatenate([ycrcb[:b, :].reshape(-1, 3), ycrcb[:, :b].reshape(-1, 3),
                            ycrcb[:, -b:].reshape(-1, 3)])
    fond_cr = float(np.percentile(bords[:, 1], 95))
    if fond_cr < cr_med - 3:                    # le fond est moins rouge que la peau
        cr_min = int(max(cr_min, min(fond_cr + 2, cr_med - 3)))
    return SeuilsPeau(cb_min, cb_max, cr_min, cr_max)


def part_de_peau(image_bgr, seuils):
    """Proportion des pixels de l'image considérés comme de la peau (de 0 à 1)."""
    return float((masque_peau(image_bgr, seuils) > 0).mean())


def masque_mouvement(image_bgr, fond_bgr, seuil=None):
    """Pixels qui diffèrent du fond appris (image prise sans la main).
    Sans seuil donné, on utilise la méthode d'Otsu sur l'image de différence."""
    diff = cv2.absdiff(cv2.GaussianBlur(image_bgr, (5, 5), 0),
                       cv2.GaussianBlur(fond_bgr, (5, 5), 0))
    diff = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    if seuil is None:
        _, m = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        # Otsu donne un seuil trop bas quand il n'y a presque rien dans l'image
        if _ < 15:
            _, m = cv2.threshold(diff, 15, 255, cv2.THRESH_BINARY)
    else:
        _, m = cv2.threshold(diff, seuil, 255, cv2.THRESH_BINARY)
    return m


def boucher_petits_trous(masque, aire_max_ratio=0.003):
    """Remplit les petits trous à l'intérieur de la main (reflets, ombres).
    Les grands trous sont gardés : le rond du « O » ou du « F » aide à reconnaître la lettre."""
    inverse = cv2.bitwise_not(masque)
    n, etiquettes, stats, _ = cv2.connectedComponentsWithStats(inverse, connectivity=4)
    h, w = masque.shape
    rempli = masque.copy()
    for i in range(1, n):
        x, y, bw, bh, aire = stats[i]
        touche_bord = x == 0 or y == 0 or x + bw == w or y + bh == h
        if not touche_bord and aire < aire_max_ratio * masque.size:
            rempli[etiquettes == i] = 255
    return rempli


def plus_grande_composante(masque, aire_min_ratio=0.02):
    """Garde seulement la plus grande composante connexe, si elle est assez grande."""
    n, etiquettes, stats, _ = cv2.connectedComponentsWithStats(masque, connectivity=8)
    if n <= 1:
        return np.zeros_like(masque)
    aires = stats[1:, cv2.CC_STAT_AREA]
    i = 1 + int(np.argmax(aires))
    if stats[i, cv2.CC_STAT_AREA] < aire_min_ratio * masque.size:
        return np.zeros_like(masque)
    return np.where(etiquettes == i, 255, 0).astype(np.uint8)


def taille_impaire(x):
    x = max(3, int(round(x)))
    return x if x % 2 == 1 else x + 1


def nettoyer_masque(masque):
    """Filtre médian, ouverture, fermeture, petits trous bouchés, plus grande composante.
    La taille des filtres est proportionnelle à la taille de l'image (environ 1,5 % et 2,5 %)."""
    etapes = {}
    d = min(masque.shape)
    m = cv2.medianBlur(masque, taille_impaire(d * 0.02))
    etapes["median"] = m
    el_o = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (taille_impaire(d * 0.015),) * 2)
    el_f = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (taille_impaire(d * 0.025),) * 2)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, el_o)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, el_f)
    etapes["morphologie"] = m
    m = boucher_petits_trous(m)
    m = plus_grande_composante(m)
    etapes["composante"] = m
    if config.COUPER_AVANT_BRAS:
        m, etapes["paume"] = couper_avant_bras(m)
    etapes["main"] = m
    return m, etapes


def couper_avant_bras(masque, rapport=None):
    """Retire le poignet et l'avant-bras du masque (manches courtes, bras nus).

    1. Transformée de distance : chaque pixel de la main reçoit sa distance au bord du
       masque. Le maximum est le centre de la paume, sa valeur est le rayon de la paume.
    2. Le bras sort forcément par un bord du cadre : la moyenne des pixels du masque qui
       touchent le bord, vue depuis le centre de la paume, donne la direction du bras.
    3. On enlève tout ce qui est plus loin que « rapport » fois le rayon de la paume dans
       cette direction (le poignet est à environ 1,2 à 1,5 rayon du centre).
    Si le masque ne touche aucun bord, il n'y a pas de bras visible : on ne coupe rien.
    Renvoie le masque et (centre, rayon, direction) pour l'affichage, ou None.
    """
    rapport = config.RAPPORT_POIGNET if rapport is None else rapport
    if not masque.any():
        return masque, None
    # bord noir d'un pixel : sinon, un masque blanc partout (mauvais calibrage) n'a aucun
    # bord et la distance devient infinie
    bordee = cv2.copyMakeBorder(masque, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    distance = cv2.distanceTransform(bordee, cv2.DIST_L2, 5)[1:-1, 1:-1]
    rayon = float(distance.max())
    if not np.isfinite(rayon) or rayon <= 0:
        return masque, None
    cy, cx = np.unravel_index(int(np.argmax(distance)), distance.shape)
    h, w = masque.shape
    bord = np.zeros_like(masque, dtype=bool)
    bord[:2, :], bord[-2:, :], bord[:, :2], bord[:, -2:] = True, True, True, True
    ys, xs = np.nonzero((masque > 0) & bord)
    if len(xs) < max(3, 0.5 * rayon):          # aucun bras ne sort du cadre
        return masque, ((cx, cy), rayon, None)
    dx, dy = xs.mean() - cx, ys.mean() - cy
    norme = np.hypot(dx, dy)
    if norme < 1e-6:
        return masque, ((cx, cy), rayon, None)
    dx, dy = dx / norme, dy / norme
    yy, xx = np.mgrid[0:h, 0:w]
    projection = (xx - cx) * dx + (yy - cy) * dy   # distance au centre, vers le bras
    coupe = np.where(projection > rapport * rayon, 0, masque).astype(np.uint8)
    coupe = plus_grande_composante(coupe, aire_min_ratio=0)
    if coupe.sum() < 0.5 * masque.sum():       # sécurité : on aurait coupé la main
        return masque, ((cx, cy), rayon, None)
    return coupe, ((cx, cy), rayon, (dx, dy))


def boite_carree(masque, marge=0.15):
    """Boîte englobante carrée (x1, y1, x2, y2) autour du masque, avec une marge."""
    ys, xs = np.nonzero(masque)
    if len(xs) == 0:
        return None
    x1, x2, y1, y2 = xs.min(), xs.max(), ys.min(), ys.max()
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    cote = max(x2 - x1, y2 - y1) * (1 + 2 * marge)
    h, w = masque.shape
    x1, x2 = int(max(0, cx - cote / 2)), int(min(w, cx + cote / 2))
    y1, y2 = int(max(0, cy - cote / 2)), int(min(h, cy + cote / 2))
    return x1, y1, x2, y2


def vers_cnn(image_bgr, boite, masque=None, masquer_fond=False, taille=config.TAILLE_CNN):
    """Découpe la main, passe en niveaux de gris, étire l'histogramme et réduit en 28 x 28.

    Renvoie un tableau float entre 0 et 1 de forme (28, 28), comme Sign MNIST.
    """
    x1, y1, x2, y2 = boite
    gris = cv2.cvtColor(image_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY).astype(np.float32)
    if masquer_fond and masque is not None:
        m = masque[y1:y2, x1:x2] > 0
        gris[~m] = gris[m].mean() if m.any() else 0
    # on remet le carré au bon format s'il touche le bord de l'image
    h, w = gris.shape
    if h != w:
        c = max(h, w)
        carre = np.full((c, c), gris.mean(), np.float32)
        carre[(c - h) // 2:(c - h) // 2 + h, (c - w) // 2:(c - w) // 2 + w] = gris
        gris = carre
    petit = cv2.resize(gris, (taille, taille), interpolation=cv2.INTER_AREA)
    # étirement linéaire de l'histogramme entre 0 et 1
    mn, mx = petit.min(), petit.max()
    return (petit - mn) / (mx - mn + 1e-6)


def chaine_complete(image_bgr, seuils, fond_bgr=None, zone=config.ZONE, masquer_fond=False,
                    taille=config.TAILLE_CNN):
    """Applique toute la chaîne à une image de la webcam.

    Renvoie un dictionnaire avec toutes les étapes intermédiaires. Les clés utiles :
      'entree_cnn' : image taille x taille prête pour le CNN (None si pas de main)
      'boite'      : boîte de la main dans l'image complète (None si pas de main)
    """
    r = {}
    roi, (zx1, zy1, _, _) = extraire_zone(image_bgr, zone)
    r["zone"] = roi
    r["position_zone"] = (zx1, zy1)
    m = masque_peau(roi, seuils)
    r["peau"] = m
    if fond_bgr is not None:
        fond_roi, _ = extraire_zone(fond_bgr, zone)
        mv = masque_mouvement(roi, fond_roi)
        r["mouvement"] = mv
        m = cv2.bitwise_and(m, mv)
        r["peau_et_mouvement"] = m
    propre, etapes = nettoyer_masque(m)
    r.update(etapes)
    # Le masque est replacé dans l'image entière avant de calculer la boîte et de découper :
    # si la main touche le bord du cadre jaune, on garde quand même tout le carré autour
    # d'elle (comme les photos d'entraînement, découpées dans l'image entière).
    masque_image = np.zeros(image_bgr.shape[:2], np.uint8)
    masque_image[zy1:zy1 + propre.shape[0], zx1:zx1 + propre.shape[1]] = propre
    boite = boite_carree(masque_image)
    if boite is None:
        r["boite"] = None
        r["entree_cnn"] = None
        return r
    r["entree_cnn"] = vers_cnn(image_bgr, boite, masque_image, masquer_fond, taille)
    r["boite"] = boite
    return r


def panneau_debug(r, hauteur=160):
    """Petite image qui montre les étapes (zone, peau, masque final, entrée du CNN)."""
    def redim(img):
        if img is None:
            img = np.zeros((hauteur, hauteur), np.uint8)
        if img.dtype != np.uint8:
            img = (np.clip(img, 0, 1) * 255).astype(np.uint8)
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        h, w = img.shape[:2]
        return cv2.resize(img, (int(w * hauteur / h), hauteur),
                          interpolation=cv2.INTER_NEAREST)

    morceaux = [redim(r.get("zone")), redim(r.get("peau")), redim(r.get("main")),
                redim(r.get("entree_cnn"))]
    return np.hstack(morceaux)
