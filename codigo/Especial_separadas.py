import cv2
import numpy as np
import pandas as pd
import math
import matplotlib.pyplot as plt
import os
import glob
from pathlib import Path
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

# ==========================================
# CONFIGURACIÓN
# ==========================================
IMAGENES = sorted(glob.glob('boles/*.jpg')) + sorted(glob.glob('boles/*.png')) + sorted(glob.glob('boles/*.jpeg'))

if not IMAGENES:
    print("❌ No se encontraron imágenes en 'boles/'")
    exit(1)

print(f"\n{'='*70}")
print(f"📂 IMÁGENES:  {len(IMAGENES)}")
print(f"{'='*70}")
for i, img in enumerate(IMAGENES, 1):
    print(f"   {i}. {img}")
print(f"{'='*70}\n")

CARPETA_RESULTADOS = 'resultados_para_weka'
os.makedirs(CARPETA_RESULTADOS, exist_ok=True)

# ==========================================
# EXTRACCIÓN DE FEATURES
# ==========================================
def extraer_features_contorno(img_original, contour, objeto_id):
    """Extrae features compatibles con Weka"""
    x, y, w, h = cv2.boundingRect(contour)
    
    roi = img_original[y:y+h, x:x+w]
    if roi.size == 0:
        return None, None
    
    mask = np.zeros(img_original.shape[:2], dtype=np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, -1)
    roi_mask = mask[y:y+h, x:x+w]
    
    features = {'ObjetoID': objeto_id}
    
    M = cv2.moments(contour)
    if M['m00'] == 0:
        return None, None
    
    # Momentos Hu (1-7)
    hu = cv2.HuMoments(M)
    for i in range(7):
        val = hu[i][0]
        features[f'Hu{i+1}'] = -1 * math.copysign(1.0, val) * math.log10(abs(val)) if val != 0 else 0
    
    # Color
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    media_hsv = cv2.mean(hsv, mask=roi_mask)
    media_bgr = cv2.mean(roi, mask=roi_mask)
    
    features['Mean_Hue'] = media_hsv[0]
    features['Mean_Sat'] = media_hsv[1]
    features['Mean_Val'] = media_hsv[2]
    features['Mean_R'] = media_bgr[2]
    features['Mean_G'] = media_bgr[1]
    features['Mean_B'] = media_bgr[0]
    
    # Geometría
    area = cv2.contourArea(contour)
    perimetro = cv2.arcLength(contour, True)
    features['Circularidad'] = (4 * np.pi * area) / (perimetro**2) if perimetro > 0 else 0
    features['clase'] = '?'
    
    return features, roi

# ==========================================
# SEGMENTACIÓN CON GRABCUT
# ==========================================
def segmentar_con_grabcut(img):
    """Usa GrabCut para eliminar el fondo"""
    h, w = img.shape[:2]
    
    mask = np.zeros((h, w), np.uint8)
    
    margin_h = int(h * 0.05)
    margin_w = int(w * 0.05)
    rect = (margin_w, margin_h, w - 2*margin_w, h - 2*margin_h)
    
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    
    cv2.grabCut(img, mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)
    
    mask_fg = np.where((mask == 2) | (mask == 0), 0, 1).astype('uint8') * 255
    
    # Limpieza morfológica
    kernel = np.ones((3, 3), np.uint8)
    mask_fg = cv2.morphologyEx(mask_fg, cv2.MORPH_CLOSE, kernel, iterations=3)
    mask_fg = cv2.morphologyEx(mask_fg, cv2.MORPH_OPEN, kernel, iterations=2)
    
    return mask_fg

# ==========================================
# ANÁLISIS DE ESCENA
# ==========================================
def analizar_escena(mask):
    """Determina el tipo de escena y estrategia a usar"""
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    dist_smooth = cv2.GaussianBlur(dist, (5, 5), 0)
    
    # Encontrar picos locales
    local_max = peak_local_max(
        dist_smooth,
        min_distance=20,
        threshold_rel=0.2,
        labels=mask,
        exclude_border=10
    )
    
    num_picos = len(local_max)
    
    # Decidir estrategia
    if num_picos == 0:
        estrategia = "FRUTA_SOLA"
    elif num_picos <= 3:
        estrategia = "POCAS_FRUTAS"
    elif num_picos <= 10:
        estrategia = "NORMAL"
    else:
        estrategia = "MUCHAS_FRUTAS"
    
    return estrategia, num_picos

# ==========================================
# DIVISIÓN POR COLOR HSV - BALANCEADA
# ==========================================
def dividir_por_color_hsv(img, mask):
    """Divide la máscara en regiones por rangos de color HSV"""
    h, w = img.shape[:2]
    area_imagen = h * w
    
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h_channel = hsv[:, :, 0]
    
    # RANGOS BALANCEADOS (no tan amplios, no tan estrechos)
    rangos_color = [
        (0, 10, "rojo1"),
        (170, 180, "rojo2"),
        (10, 25, "naranja"),
        (25, 45, "amarillo"),
        (45, 75, "amarillo_verde"),
        (75, 100, "verde"),
        (100, 140, "verde_azul"),
        (140, 160, "morado")
    ]
    
    contornos_por_color = []
    
    for (h_min, h_max, nombre) in rangos_color:
        # Máscara del rango de color
        mask_color = cv2.inRange(h_channel, h_min, h_max)
        mask_color = cv2.bitwise_and(mask_color, mask)
        
        # Limpieza morfológica MODERADA
        kernel = np.ones((5, 5), np.uint8)
        mask_color = cv2.morphologyEx(mask_color, cv2.MORPH_CLOSE, kernel, iterations=3)
        mask_color = cv2.morphologyEx(mask_color, cv2.MORPH_OPEN, kernel, iterations=2)
        
        # Verificar si hay suficiente área
        area_color = cv2.countNonZero(mask_color)
        if area_color > area_imagen * 0.005:
            
            # Encontrar contornos
            contours, _ = cv2.findContours(mask_color, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area_imagen * 0.003 < area < area_imagen * 0.3:  # BALANCEADO
                    contornos_por_color.append(cnt)
    
    return contornos_por_color

# ==========================================
# WATERSHED ADAPTATIVO
# ==========================================
def aplicar_watershed_adaptativo(img, mask, num_picos):
    """Aplica Watershed con parámetros adaptativos"""
    
    # Ajustar min_distance según complejidad
    if num_picos <= 5:
        min_dist = 25
    elif num_picos <= 10:
        min_dist = 20
    else:
        min_dist = 18
    
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    dist_smooth = cv2.GaussianBlur(dist, (5, 5), 0)
    
    local_max = peak_local_max(
        dist_smooth,
        min_distance=min_dist,
        threshold_rel=0.2,  # BALANCEADO (no muy bajo, no muy alto)
        labels=mask,
        exclude_border=10
    )
    
    if len(local_max) == 0:
        return None, 0
    
    # Crear marcadores
    markers = np.zeros(dist.shape, dtype=np.int32)
    for idx, (y, x) in enumerate(local_max, start=1):
        markers[y, x] = idx
    
    markers = ndi.maximum_filter(markers, size=7)
    labels = watershed(-dist, markers, mask=mask)
    
    return labels, len(np.unique(labels)) - 1

# ==========================================
# FUSIÓN DE REGIONES - LA CLAVE DEL PROBLEMA
# ==========================================
def calcular_distancia_contornos(cnt1, cnt2):
    """Calcula la distancia mínima entre dos contornos"""
    min_dist = float('inf')
    for pt1 in cnt1[::5]: 
        for pt2 in cnt2[::5]:
            dist = np.linalg.norm(pt1[0] - pt2[0])
            if dist < min_dist:
                min_dist = dist
    return min_dist

def fusionar_regiones_similares(contornos, img):
    """Fusiona contornos adyacentes del mismo color - BALANCEADO"""
    if len(contornos) <= 1:
        return contornos
    
    contornos_finales = []
    fusionados = set()
    
    for i, cnt1 in enumerate(contornos):
        if i in fusionados:
            continue
        
        # Máscara y color promedio
        mask1 = np.zeros(img.shape[:2], dtype=np.uint8)
        cv2.drawContours(mask1, [cnt1], -1, 255, -1)
        hsv1 = cv2.mean(cv2.cvtColor(img, cv2.COLOR_BGR2HSV), mask=mask1)
        
        regiones_a_fusionar = [cnt1]
        
        for j in range(i+1, len(contornos)):
            if j in fusionados:
                continue
            
            cnt2 = contornos[j]
            
            # ¿Están cerca?  - UMBRAL FIJO PEQUEÑO
            distancia = calcular_distancia_contornos(cnt1, cnt2)
            
            if distancia < 20:  # CLAVE: Solo fusionar si están MUY cerca (antes era 50)
                mask2 = np.zeros(img.shape[:2], dtype=np.uint8)
                cv2.drawContours(mask2, [cnt2], -1, 255, -1)
                hsv2 = cv2.mean(cv2.cvtColor(img, cv2.COLOR_BGR2HSV), mask=mask2)
                
                # ¿Mismo color? - CRITERIOS BALANCEADOS
                dif_hue = abs(hsv1[0] - hsv2[0])
                dif_sat = abs(hsv1[1] - hsv2[1])
                
                if dif_hue < 10 and dif_sat < 40:  # BALANCEADO
                    regiones_a_fusionar.append(cnt2)
                    fusionados.add(j)
        
        # Fusionar
        if len(regiones_a_fusionar) > 1:
            puntos_combinados = np.vstack(regiones_a_fusionar)
            hull = cv2.convexHull(puntos_combinados)
            contornos_finales.append(hull)
        else:
            contornos_finales.append(cnt1)
    
    return contornos_finales

# ==========================================
# VALIDACIÓN - MÁS PERMISIVA
# ==========================================
def validar_contorno(cnt, area_imagen):
    """Valida si un contorno es una fruta válida - BALANCEADO"""
    area = cv2.contourArea(cnt)
    perimetro = cv2.arcLength(cnt, True)
    
    # 1. Área válida - PERMISIVA
    if not (area_imagen * 0.002 < area < area_imagen * 0.25):  # AUMENTADO máximo
        return False
    
    # 2. Circularidad mínima - MUY PERMISIVA
    if perimetro == 0:
        return False
    
    circularidad = (4 * np.pi * area) / (perimetro ** 2)
    if circularidad < 0.15:  # REDUCIDO (era 0.3, demasiado estricto)
        return False
    
    # 3. Relación de aspecto - PERMISIVA
    x, y, w, h = cv2.boundingRect(cnt)
    if h == 0:
        return False
    
    aspect_ratio = w / h
    if aspect_ratio > 4 or aspect_ratio < 0.25:  # MÁS PERMISIVO
        return False
    
    return True

# ==========================================
# DETECCIÓN ADAPTATIVA
# ==========================================
def detectar_frutas_adaptativo(img, mask):
    """Detecta frutas usando estrategia adaptativa"""
    h, w = img.shape[:2]
    area_imagen = h * w
    
    # 1. ANALIZAR ESCENA
    estrategia, num_picos = analizar_escena(mask)
    
    print(f"   📊 Análisis:     {num_picos} picos detectados")
    print(f"   🎯 Estrategia:  {estrategia}")
    
    contornos_candidatos = []
    
    # ==========================================
    # ESTRATEGIA 1: FRUTA SOLA
    # ==========================================
    if estrategia == "FRUTA_SOLA":
        print("   🍎 Aplicando:    Contorno completo")
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            cnt = max(contours, key=cv2.contourArea)
            contornos_candidatos = [cnt]
    
    # ==========================================
    # ESTRATEGIA 2: POCAS FRUTAS
    # ==========================================
    elif estrategia == "POCAS_FRUTAS":
        print("   🎨 Aplicando:  División por color")
        contornos_candidatos = dividir_por_color_hsv(img, mask)
        
        if len(contornos_candidatos) < 2:
            print("   🌊 Complementando con Watershed...")
            labels, num_ws = aplicar_watershed_adaptativo(img, mask, num_picos)
            if labels is not None:
                for label_id in np.unique(labels):
                    if label_id == 0:
                        continue
                    mask_obj = np.zeros(mask.shape, dtype=np.uint8)
                    mask_obj[labels == label_id] = 255
                    contours, _ = cv2.findContours(mask_obj, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    if contours:
                        contornos_candidatos.append(max(contours, key=cv2.contourArea))
    
    # ==========================================
    # ESTRATEGIA 3: NORMAL (Watershed prioritario)
    # ==========================================
    elif estrategia == "NORMAL":
        print("   🌊 Aplicando:  Watershed + División por color")
        
        # Primero Watershed
        labels, num_ws = aplicar_watershed_adaptativo(img, mask, num_picos)
        if labels is not None and num_ws > 0:
            for label_id in np.unique(labels):
                if label_id == 0:
                    continue
                mask_obj = np.zeros(mask.shape, dtype=np.uint8)
                mask_obj[labels == label_id] = 255
                contours, _ = cv2.findContours(mask_obj, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    cnt = max(contours, key=cv2.contourArea)
                    area = cv2.contourArea(cnt)
                    
                    # Si la región es muy grande, subdividir por color
                    if area > area_imagen * 0.2:
                        print(f"      ⚠️ Región grande detectada, subdividiendo...")
                        sub_contornos = dividir_por_color_hsv(img, mask_obj)
                        contornos_candidatos.extend(sub_contornos)
                    else:
                        contornos_candidatos.append(cnt)
        
        # Complementar con división por color
        contornos_color = dividir_por_color_hsv(img, mask)
        contornos_candidatos.extend(contornos_color)
    
    # ==========================================
    # ESTRATEGIA 4: MUCHAS FRUTAS
    # ==========================================
    else:
        print("   🌊 Aplicando:  Watershed agresivo")
        labels, num_ws = aplicar_watershed_adaptativo(img, mask, num_picos)
        
        if labels is not None: 
            for label_id in np.unique(labels):
                if label_id == 0:
                    continue
                mask_obj = np.zeros(mask.shape, dtype=np.uint8)
                mask_obj[labels == label_id] = 255
                contours, _ = cv2.findContours(mask_obj, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    contornos_candidatos.append(max(contours, key=cv2.contourArea))
    
    # ==========================================
    # FUSIÓN CONSERVADORA (SOLO SI HAY MUCHOS)
    # ==========================================
    if len(contornos_candidatos) > 5:  # AUMENTADO de 3 a 5
        print(f"   🔗 Fusionando regiones similares...")
        contornos_candidatos = fusionar_regiones_similares(contornos_candidatos, img)
    
    # ==========================================
    # VALIDACIÓN
    # ==========================================
    contornos_validos = []
    for cnt in contornos_candidatos:
        if validar_contorno(cnt, area_imagen):
            contornos_validos.append(cnt)
    
    # Eliminar duplicados
    contornos_finales = []
    for i, cnt1 in enumerate(contornos_validos):
        es_duplicado = False
        M1 = cv2.moments(cnt1)
        if M1['m00'] == 0:
            continue
        cx1 = int(M1['m10'] / M1['m00'])
        cy1 = int(M1['m01'] / M1['m00'])
        
        for cnt2 in contornos_finales:
            M2 = cv2.moments(cnt2)
            if M2['m00'] == 0:
                continue
            cx2 = int(M2['m10'] / M2['m00'])
            cy2 = int(M2['m01'] / M2['m00'])
            
            distancia = np.sqrt((cx1-cx2)**2 + (cy1-cy2)**2)
            if distancia < 30: 
                es_duplicado = True
                break
        
        if not es_duplicado:
            contornos_finales.append(cnt1)
    
    # Limitar a máximo 20 objetos
    if len(contornos_finales) > 20:
        contornos_finales = sorted(contornos_finales, key=cv2.contourArea, reverse=True)[:20]
    
    return contornos_finales

# ==========================================
# PROCESAMIENTO PRINCIPAL
# ==========================================
def procesar_imagen(ruta_img):
    """Procesa imagen con detección adaptativa"""
    img = cv2.imread(ruta_img)
    if img is None:
        print(f"❌ Error: {ruta_img}")
        return None, None
    
    nombre_img = Path(ruta_img).stem
    print(f"\n{'='*70}")
    print(f"🔍 {nombre_img}")
    print(f"{'='*70}")
    
    # Segmentación con GrabCut
    print("🎨 Aplicando GrabCut...")
    mask = segmentar_con_grabcut(img)
    
    pixeles = cv2.countNonZero(mask)
    porcentaje = (pixeles / (mask.shape[0] * mask.shape[1])) * 100
    print(f"📊 Máscara:    {pixeles:,} px ({porcentaje:.1f}%)")
    
    # Detección adaptativa
    print("🔍 Detectando frutas...")
    contornos_finales = detectar_frutas_adaptativo(img, mask)
    
    print(f"✅ Total detectado: {len(contornos_finales)} objetos")
    
    # Preparar visualizaciones
    img_boxes = img.copy()
    img_mask = np.zeros_like(img)
    img_numeros = img.copy()
    
    lista_datos = []
    objetos_validos = []
    
    colores = [(255,100,100), (100,255,100), (100,100,255), (255,255,100), 
               (255,100,255), (100,255,255), (200,150,100), (150,200,100), 
               (100,150,200), (255,200,100), (200,100,255), (100,200,255),
               (180,120,180), (120,180,120), (180,180,120), (255,150,150),
               (150,255,150), (150,150,255), (255,200,200), (200,255,200)]
    
    objeto_id = 0
    
    for cnt in contornos_finales:
        objeto_id += 1
        color = colores[objeto_id % len(colores)]
        
        # Extraer features
        datos, roi = extraer_features_contorno(img, cnt, objeto_id)
        
        if datos and roi is not None:
            lista_datos.append(datos)
            
            # Visualizaciones
            cv2.drawContours(img_boxes, [cnt], -1, color, 3)
            cv2.drawContours(img_mask, [cnt], -1, color, -1)
            
            M = cv2.moments(cnt)
            if M['m00'] > 0:
                cx = int(M['m10'] / M['m00'])
                cy = int(M['m01'] / M['m00'])
                
                cv2.putText(img_numeros, str(objeto_id), (cx-20, cy+10),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,0), 3)
                cv2.putText(img_boxes, f"#{objeto_id}", (cx-20, cy-20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
            cv2.imwrite(os.path.join(CARPETA_RESULTADOS, f"{nombre_img}_objeto_{objeto_id:02d}.jpg"), roi)
            objetos_validos.append((objeto_id, roi, cv2.contourArea(cnt)))
    
    print(f"\n🔲 TOTAL:   {len(objetos_validos)} objetos guardados")
    
    # Overlay
    img_overlay = cv2.addWeighted(img, 0.6, img_mask, 0.4, 0)
    
    # Guardar
    cv2.imwrite(os.path.join(CARPETA_RESULTADOS, f"{nombre_img}_original.jpg"), img)
    cv2.imwrite(os.path.join(CARPETA_RESULTADOS, f"{nombre_img}_cajas.jpg"), img_boxes)
    cv2.imwrite(os.path.join(CARPETA_RESULTADOS, f"{nombre_img}_mascaras.jpg"), img_mask)
    cv2.imwrite(os.path.join(CARPETA_RESULTADOS, f"{nombre_img}_numeros.jpg"), img_numeros)
    cv2.imwrite(os.path.join(CARPETA_RESULTADOS, f"{nombre_img}_overlay.jpg"), img_overlay)
    
    # Visualización
    fig = plt.figure(figsize=(16,10))
    
    plt.subplot(2,3,1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title(f"1. Original\n{nombre_img}", fontweight='bold')
    plt.axis('off')
    
    plt.subplot(2,3,2)
    plt.imshow(mask, cmap='gray')
    plt.title(f"2. GrabCut\n{porcentaje:.1f}%")
    plt.axis('off')
    
    plt.subplot(2,3,3)
    plt.imshow(cv2.cvtColor(img_boxes, cv2.COLOR_BGR2RGB))
    plt.title(f"3. Detecciones\n{len(objetos_validos)} objetos", fontweight='bold')
    plt.axis('off')
    
    plt.subplot(2,3,4)
    plt.imshow(cv2.cvtColor(img_numeros, cv2.COLOR_BGR2RGB))
    plt.title("4. Numeración")
    plt.axis('off')
    
    plt.subplot(2,3,5)
    plt.imshow(cv2.cvtColor(img_mask, cv2.COLOR_BGR2RGB))
    plt.title("5. Máscaras")
    plt.axis('off')
    
    plt.subplot(2,3,6)
    plt.imshow(cv2.cvtColor(img_overlay, cv2.COLOR_BGR2RGB))
    plt.title("6. Overlay")
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig(os.path.join(CARPETA_RESULTADOS, f"{nombre_img}_analisis.jpg"), dpi=150, bbox_inches='tight')
    plt.show()
    
    return nombre_img, lista_datos

# ==========================================
# EJECUCIÓN
# ==========================================
if __name__ == "__main__":
    print("🚀 DETECTOR ADAPTATIVO BALANCEADO")
    print("="*70)
    print("📌 Estrategias:   FRUTA_SOLA | POCAS_FRUTAS | NORMAL | MUCHAS_FRUTAS")
    print("="*70)
    
    resumen_global = []
    
    for ruta in IMAGENES: 
        if os.path.exists(ruta):
            nombre_bol, datos = procesar_imagen(ruta)
            
            if datos:
                df_bol = pd.DataFrame(datos)
                
                cols_orden = ['Mean_Hue', 'Mean_Sat', 'Mean_Val',
                             'Mean_R', 'Mean_G', 'Mean_B', 'Circularidad',
                             'Hu1', 'Hu2', 'Hu3', 'Hu4', 'Hu5', 'Hu6', 'Hu7', 'clase']
                
                df_bol = df_bol[cols_orden]
                
                csv_path = os.path.join(CARPETA_RESULTADOS, f"{nombre_bol}.csv")
                df_bol.to_csv(csv_path, index=False)
                
                print(f"✅ CSV:   {csv_path} ({len(datos)} objetos)")
                
                resumen_global.append({'bol': nombre_bol, 'objetos': len(datos), 'csv': f"{nombre_bol}.csv"})
            else:
                print(f"⚠️ No se detectaron objetos en {nombre_bol}")
                resumen_global.append({'bol': nombre_bol, 'objetos': 0, 'csv': 'N/A'})
    
    print(f"\n{'='*70}")
    print("✅ PROCESO COMPLETADO")
    print(f"{'='*70}\n")
    
    print("📊 RESUMEN FINAL:")
    print("-" * 70)
    total_objetos = 0
    for item in resumen_global:
        print(f"   {item['bol']:15s}:   {item['objetos']:3d} objetos → {item['csv']}")
        total_objetos += item['objetos']
    print("-" * 70)
    print(f"   TOTAL:  {total_objetos} objetos detectados en {len(resumen_global)} imágenes")
    print("=" * 70)
    
    print(f"\n📁 Carpeta:   {CARPETA_RESULTADOS}/")
    print("🎯 Carga los CSV en Weka para clasificar")
    print("="*70)