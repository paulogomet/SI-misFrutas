"""
MÓDULO 3: DETECCIÓN DE FRUTAS EN BOLES
Detecta y clasifica frutas en imágenes de boles.
"""

import cv2
import numpy as np
import os
import csv
import math
from collections import Counter

# ============== CONFIGURACIÓN ==============
CARPETA_BOLES = 'boles/'
CARPETA_RESULTADOS = 'resultados/'
CSV_ENTRENAMIENTO = 'dataset_frutas.csv'
K_VECINOS = 5  # Número de vecinos para KNN
# ===========================================

# Colores para visualización (BGR)
COLORES_FRUTAS = {
    'Manzana': (0, 0, 255),
    'Manzana_roja': (0, 0, 255),
    'Manzana_verde': (0, 255, 0),
    'Platano': (0, 255, 255),
    'Banana': (0, 255, 255),
    'Naranja': (0, 165, 255),
    'Pera': (0, 200, 100),
    'Limon': (0, 255, 200),
    'Fresa': (147, 20, 255),
    'Uva': (255, 0, 128),
    'Kiwi': (0, 128, 0),
    'Melocoton': (180, 200, 255),
    'Durazno': (180, 200, 255),
    'Ciruela': (128, 0, 128),
    'Mandarina': (0, 140, 255),
    'Sandia': (0, 100, 0),
    'Melon': (200, 255, 200),
    'Piña': (0, 200, 255),
    'Mango': (0, 180, 255),
    'Cereza': (50, 50, 200),
}
COLOR_DEFAULT = (200, 200, 200)


# ============== FUNCIONES DE CARGA ==============

def cargar_datos_entrenamiento(ruta_csv):
    """Carga el CSV de entrenamiento."""
    datos = []
    
    with open(ruta_csv, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        
        for fila in reader:
            try:
                caracteristicas = [
                    float(fila['Mean_Hue']),
                    float(fila['Mean_Sat']),
                    float(fila['Mean_Val']),
                    float(fila['Mean_R']),
                    float(fila['Mean_G']),
                    float(fila['Mean_B']),
                    float(fila['Std_Hue']),
                    float(fila['Std_Sat']),
                    float(fila['Std_Val']),
                    float(fila['Circularidad']),
                    float(fila['Aspect_Ratio']),
                    float(fila['Extension']),
                    float(fila['Solidez']),
                    float(fila['Textura']),
                    float(fila['Hu1']),
                    float(fila['Hu2']),
                    float(fila['Hu3']),
                    float(fila['Hu4']),
                    float(fila['Hu5']),
                    float(fila['Hu6']),
                    float(fila['Hu7']),
                ]
                clase = fila['clase']
                datos.append((caracteristicas, clase))
            except (KeyError, ValueError) as e:
                continue
    
    return datos


# ============== CLASIFICADOR KNN ==============

def normalizar_caracteristicas(caracteristicas, mins, maxs):
    """Normaliza características al rango [0, 1]."""
    normalizadas = []
    for i, val in enumerate(caracteristicas):
        rango = maxs[i] - mins[i]
        if rango > 0:
            normalizadas.append((val - mins[i]) / rango)
        else:
            normalizadas.append(0)
    return normalizadas


def calcular_estadisticas_entrenamiento(datos):
    """Calcula min y max de cada característica para normalización."""
    if not datos:
        return None, None
    
    num_features = len(datos[0][0])
    mins = [float('inf')] * num_features
    maxs = [float('-inf')] * num_features
    
    for caracteristicas, _ in datos:
        for i, val in enumerate(caracteristicas):
            mins[i] = min(mins[i], val)
            maxs[i] = max(maxs[i], val)
    
    return mins, maxs


def clasificar_knn(caracteristicas, datos_entrenamiento, mins, maxs, k=5):
    """Clasifica usando K-Nearest Neighbors con normalización."""
    
    # Normalizar la muestra a clasificar
    caract_norm = normalizar_caracteristicas(caracteristicas, mins, maxs)
    
    distancias = []
    
    for caract_train, clase in datos_entrenamiento:
        # Normalizar muestra de entrenamiento
        train_norm = normalizar_caracteristicas(caract_train, mins, maxs)
        
        # Distancia euclidiana
        dist = 0
        for i in range(len(caract_norm)):
            dist += (caract_norm[i] - train_norm[i]) ** 2
        dist = math.sqrt(dist)
        
        distancias.append((dist, clase))
    
    # Ordenar y tomar los k más cercanos
    distancias. sort(key=lambda x: x[0])
    k_cercanos = distancias[:k]
    
    # Votación ponderada por distancia
    votos = {}
    for dist, clase in k_cercanos:
        peso = 1 / (dist + 0.0001)  # Evitar división por cero
        votos[clase] = votos.get(clase, 0) + peso
    
    clase_ganadora = max(votos, key=votos.get)
    
    # Calcular confianza
    total_votos = sum(votos.values())
    confianza = votos[clase_ganadora] / total_votos if total_votos > 0 else 0
    
    return clase_ganadora, confianza


# ============== EXTRACCIÓN DE CARACTERÍSTICAS ==============

def extraer_caracteristicas_fruta(img_fruta, mascara_fruta=None):
    """Extrae características de una fruta segmentada."""
    
    if img_fruta is None or img_fruta.size == 0:
        return None
    
    if img_fruta.shape[0] < 10 or img_fruta.shape[1] < 10:
        return None
    
    try:
        img_blur = cv2.GaussianBlur(img_fruta, (5, 5), 0)
        hsv = cv2.cvtColor(img_blur, cv2.COLOR_BGR2HSV)
        gris = cv2.cvtColor(img_blur, cv2.COLOR_BGR2GRAY)
        
        # Crear máscara si no se proporciona
        if mascara_fruta is None:
            canal_s = hsv[:, : , 1]
            _, mascara_fruta = cv2.threshold(
                canal_s, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            mascara_fruta = cv2.morphologyEx(mascara_fruta, cv2.MORPH_OPEN, kernel)
            mascara_fruta = cv2.morphologyEx(mascara_fruta, cv2.MORPH_CLOSE, kernel)
        
        # Encontrar contornos
        contornos, _ = cv2.findContours(
            mascara_fruta, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        
        if not contornos:
            return None
        
        cnt = max(contornos, key=cv2.contourArea)
        M = cv2.moments(cnt)
        
        if M['m00'] == 0:
            return None
        
        area = M['m00']
        perimetro = cv2.arcLength(cnt, True)
        
        if perimetro == 0:
            return None
        
        # Forma
        circularidad = (4 * np.pi * area) / (perimetro ** 2)
        
        x, y, w, h = cv2.boundingRect(cnt)
        aspect_ratio = float(w) / h if h > 0 else 0
        
        area_bbox = w * h
        extension = area / area_bbox if area_bbox > 0 else 0
        
        hull = cv2.convexHull(cnt)
        area_hull = cv2.contourArea(hull)
        solidez = area / area_hull if area_hull > 0 else 0
        
        # Momentos de Hu
        hu_moments = cv2.HuMoments(M)
        hu_data = []
        for i in range(7):
            valor = hu_moments[i][0]
            if valor != 0:
                val = -1 * math.copysign(1.0, valor) * math.log10(abs(valor))
            else:
                val = 0
            hu_data.append(val)
        
        # Color
        media_hsv = cv2.mean(hsv, mask=mascara_fruta)
        media_bgr = cv2.mean(img_fruta, mask=mascara_fruta)
        
        # Desviación estándar
        std_hsv = [0, 0, 0]
        if np.any(mascara_fruta > 0):
            for i in range(3):
                std_hsv[i] = np.std(hsv[:, : , i][mascara_fruta > 0])
        
        # Textura
        laplacian = cv2.Laplacian(gris, cv2.CV_64F)
        textura = np.var(laplacian)
        
        return [
            media_hsv[0], media_hsv[1], media_hsv[2],
            media_bgr[2], media_bgr[1], media_bgr[0],
            std_hsv[0], std_hsv[1], std_hsv[2],
            circularidad, aspect_ratio, extension, solidez,
            textura,
            hu_data[0], hu_data[1], hu_data[2], hu_data[3],
            hu_data[4], hu_data[5], hu_data[6]
        ]
        
    except Exception as e:
        return None


# ============== SEGMENTACIÓN ==============

def segmentar_frutas(img_bol):
    """
    Segmenta las frutas individuales de un bol. 
    Usa múltiples técnicas y combina resultados.
    """
    frutas = []
    altura, ancho = img_bol.shape[:2]
    
    # Preprocesamiento
    img_blur = cv2.GaussianBlur(img_bol, (7, 7), 0)
    hsv = cv2.cvtColor(img_blur, cv2.COLOR_BGR2HSV)
    
    # Método 1: Segmentación por saturación
    canal_s = hsv[:, : , 1]
    canal_v = hsv[:, :, 2]
    
    # Combinar saturación y valor
    _, mask_s = cv2.threshold(canal_s, 50, 255, cv2.THRESH_BINARY)
    _, mask_v = cv2.threshold(canal_v, 40, 255, cv2.THRESH_BINARY)
    mascara = cv2.bitwise_and(mask_s, mask_v)
    
    # Limpieza morfológica
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, kernel, iterations=2)
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, kernel, iterations=2)
    
    # Distance transform para separar frutas que se tocan
    dist_transform = cv2.distanceTransform(mascara, cv2.DIST_L2, 5)
    _, sure_fg = cv2.threshold(dist_transform, 0.3 * dist_transform.max(), 255, 0)
    sure_fg = np.uint8(sure_fg)
    
    # Encontrar contornos
    contornos, _ = cv2.findContours(
        mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    
    # Filtrar contornos por tamaño
    area_min = (altura * ancho) * 0.01   # Mínimo 1% de la imagen
    area_max = (altura * ancho) * 0.5    # Máximo 50% de la imagen
    
    for cnt in contornos:
        area = cv2.contourArea(cnt)
        
        if area_min < area < area_max:
            # Verificar forma (no muy alargado)
            x, y, w, h = cv2.boundingRect(cnt)
            ratio = max(w, h) / (min(w, h) + 1)
            
            if ratio < 3.5:  # No muy alargado
                # Recortar región
                margen = 10
                x1 = max(0, x - margen)
                y1 = max(0, y - margen)
                x2 = min(ancho, x + w + margen)
                y2 = min(altura, y + h + margen)
                
                recorte = img_bol[y1:y2, x1:x2]. copy()
                
                # Crear máscara para este contorno
                mask_cnt = np.zeros((altura, ancho), dtype=np.uint8)
                cv2.drawContours(mask_cnt, [cnt], -1, 255, -1)
                mask_recorte = mask_cnt[y1:y2, x1:x2]
                
                frutas.append({
                    'imagen': recorte,
                    'contorno': cnt,
                    'bbox': (x1, y1, x2, y2),
                    'mascara': mask_recorte,
                    'centro': (x + w // 2, y + h // 2),
                    'area':  area
                })
    
    # Ordenar por área (frutas más grandes primero)
    frutas.sort(key=lambda x: x['area'], reverse=True)
    
    return frutas


# ============== VISUALIZACIÓN ==============

def dibujar_resultados(img_original, frutas_clasificadas):
    """Dibuja contornos y etiquetas en la imagen."""
    img_resultado = img_original.copy()
    
    for fruta in frutas_clasificadas:
        contorno = fruta['contorno']
        clase = fruta['clase']
        confianza = fruta['confianza']
        bbox = fruta['bbox']
        
        # Color según la clase
        color = COLORES_FRUTAS.get(clase, COLOR_DEFAULT)
        
        # 1. Dibujar contorno relleno semi-transparente
        overlay = img_resultado.copy()
        cv2.drawContours(overlay, [contorno], -1, color, -1)
        cv2.addWeighted(overlay, 0.35, img_resultado, 0.65, 0, img_resultado)
        
        # 2. Dibujar contorno sólido
        cv2.drawContours(img_resultado, [contorno], -1, color, 3)
        
        # 3. Calcular posición para el texto
        x1, y1, x2, y2 = bbox
        
        # Texto con nombre de la fruta
        texto = clase
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.8
        thickness = 2
        
        (text_w, text_h), baseline = cv2.getTextSize(
            texto, font, font_scale, thickness
        )
        
        # Posición del texto (centrado arriba del bbox)
        text_x = x1 + (x2 - x1) // 2 - text_w // 2
        text_y = y1 - 15
        
        # Si queda fuera, ponerlo dentro
        if text_y < 25:
            text_y = y1 + 30
        if text_x < 5:
            text_x = 5
        if text_x + text_w > img_resultado.shape[1] - 5:
            text_x = img_resultado.shape[1] - text_w - 5
        
        # 4. Dibujar fondo del texto
        padding = 6
        cv2.rectangle(
            img_resultado,
            (text_x - padding, text_y - text_h - padding),
            (text_x + text_w + padding, text_y + padding),
            color, -1
        )
        
        # 5. Dibujar texto (blanco o negro según brillo del fondo)
        brillo = (color[0] + color[1] + color[2]) / 3
        color_texto = (0, 0, 0) if brillo > 127 else (255, 255, 255)
        
        cv2.putText(
            img_resultado, texto,
            (text_x, text_y),
            font, font_scale, color_texto, thickness
        )
        
        # 6. Dibujar porcentaje de confianza
        texto_conf = f"{confianza * 100:.0f}%"
        font_scale_small = 0.5
        
        (conf_w, conf_h), _ = cv2.getTextSize(
            texto_conf, font, font_scale_small, 1
        )
        
        conf_x = x1 + (x2 - x1) // 2 - conf_w // 2
        conf_y = text_y + text_h + 20
        
        cv2.putText(
            img_resultado, texto_conf,
            (conf_x, conf_y),
            font, font_scale_small, color, 2
        )
    
    return img_resultado


def crear_imagen_resumen(img_resultado, frutas_clasificadas, nombre_archivo):
    """Añade un panel de resumen a la imagen."""
    
    # Contar frutas
    conteo = Counter([f['clase'] for f in frutas_clasificadas])
    
    # Crear panel lateral
    panel_ancho = 250
    panel = np.ones((img_resultado.shape[0], panel_ancho, 3), dtype=np.uint8) * 40
    
    # Título
    cv2.putText(
        panel, "RESUMEN", (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2
    )
    cv2.line(panel, (20, 55), (panel_ancho - 20, 55), (255, 255, 255), 2)
    
    # Lista de frutas detectadas
    y_offset = 90
    for clase, cantidad in sorted(conteo.items()):
        color = COLORES_FRUTAS.get(clase, COLOR_DEFAULT)
        
        # Cuadrado de color
        cv2.rectangle(
            panel,
            (20, y_offset - 15),
            (40, y_offset + 5),
            color, -1
        )
        
        # Nombre y cantidad
        texto = f"{clase}: {cantidad}"
        cv2.putText(
            panel, texto,
            (50, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1
        )
        
        y_offset += 35
    
    # Total
    y_offset += 20
    cv2.line(panel, (20, y_offset - 15), (panel_ancho - 20, y_offset - 15), (255, 255, 255), 1)
    cv2.putText(
        panel, f"TOTAL: {len(frutas_clasificadas)}",
        (20, y_offset + 10),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2
    )
    
    # Combinar imagen con panel
    resultado_final = np.hstack([img_resultado, panel])
    
    return resultado_final


# ============== FUNCIÓN PRINCIPAL ==============

def procesar_imagen_bol(ruta_imagen, datos_entrenamiento, mins, maxs):
    """Procesa una imagen de bol de frutas."""
    
    nombre_archivo = os.path.basename(ruta_imagen)
    print(f"\n{'=' * 55}")
    print(f"🍎 Procesando: {nombre_archivo}")
    print(f"{'=' * 55}")
    
    # Cargar imagen
    img_bol = cv2.imread(ruta_imagen)
    if img_bol is None:
        print("  ❌ Error: No se pudo cargar la imagen")
        return
    
    print(f"  📐 Tamaño:  {img_bol.shape[1]}x{img_bol.shape[0]} px")
    
    # Segmentar frutas
    print("  🔍 Buscando frutas...")
    frutas = segmentar_frutas(img_bol)
    print(f"  📦 Objetos detectados: {len(frutas)}")
    
    if not frutas:
        print("  ⚠️ No se detectaron frutas")
        # Guardar imagen de debug
        nombre_sin_ext = os.path.splitext(nombre_archivo)[0]
        debug_path = os.path.join(CARPETA_RESULTADOS, f"{nombre_sin_ext}_DEBUG.jpg")
        
        hsv = cv2.cvtColor(img_bol, cv2.COLOR_BGR2HSV)
        cv2.imwrite(debug_path, hsv[: , :, 1])
        print(f"  📁 Imagen debug guardada: {debug_path}")
        return
    
    # Clasificar cada fruta
    print("  🏷️ Clasificando...")
    frutas_clasificadas = []
    
    for i, fruta in enumerate(frutas):
        caracteristicas = extraer_caracteristicas_fruta(
            fruta['imagen'], fruta['mascara']
        )
        
        if caracteristicas:
            clase, confianza = clasificar_knn(
                caracteristicas, datos_entrenamiento, mins, maxs, K_VECINOS
            )
            
            fruta['clase'] = clase
            fruta['confianza'] = confianza
            frutas_clasificadas.append(fruta)
            
            print(f"     Fruta {i + 1}: {clase} ({confianza * 100:.0f}%)")
    
    if not frutas_clasificadas:
        print("  ⚠️ No se pudo clasificar ninguna fruta")
        return
    
    # Dibujar resultados
    print("  🎨 Generando imagen resultado...")
    img_resultado = dibujar_resultados(img_bol, frutas_clasificadas)
    
    # Añadir panel de resumen
    img_final = crear_imagen_resumen(
        img_resultado, frutas_clasificadas, nombre_archivo
    )
    
    # Guardar
    nombre_sin_ext = os.path.splitext(nombre_archivo)[0]
    ruta_salida = os.path.join(CARPETA_RESULTADOS, f"{nombre_sin_ext}_RESULTADO.jpg")
    cv2.imwrite(ruta_salida, img_final)
    print(f"  💾 Guardado: {ruta_salida}")
    
    # Mostrar resumen
    conteo = Counter([f['clase'] for f in frutas_clasificadas])
    print(f"\n  📊 RESUMEN:")
    for clase, cantidad in sorted(conteo.items()):
        print(f"      {clase}: {cantidad}")
    print(f"      ─────────────")
    print(f"      TOTAL: {len(frutas_clasificadas)}")


def main():
    print("=" * 60)
    print("���🍎🍊 DETECTOR DE FRUTAS EN BOLES v2. 0 🍋🍐🍌")
    print("=" * 60)
    
    # Crear carpetas necesarias
    os.makedirs(CARPETA_RESULTADOS, exist_ok=True)
    os.makedirs(CARPETA_BOLES, exist_ok=True)
    
    # 1. Verificar CSV de entrenamiento
    if not os.path.exists(CSV_ENTRENAMIENTO):
        print(f"\n❌ Error: No se encuentra '{CSV_ENTRENAMIENTO}'")
        print(f"   Ejecuta primero:")
        print(f"   1. python 1_Multiplicar_fotos. py")
        print(f"   2. python 2_Creacion_csv. py")
        return
    
    # 2. Cargar datos de entrenamiento
    print(f"\n📚 Cargando datos de entrenamiento...")
    datos_entrenamiento = cargar_datos_entrenamiento(CSV_ENTRENAMIENTO)
    
    if not datos_entrenamiento: 
        print(f"❌ Error: No se pudieron cargar datos del CSV")
        return
    
    print(f"   ✅ {len(datos_entrenamiento)} muestras cargadas")
    
    # Mostrar clases disponibles
    clases = sorted(set([clase for _, clase in datos_entrenamiento]))
    print(f"   📋 Clases:  {', '.join(clases)}")
    
    # Calcular estadísticas para normalización
    mins, maxs = calcular_estadisticas_entrenamiento(datos_entrenamiento)
    
    # 3. Verificar imágenes de boles
    archivos = [f for f in os.listdir(CARPETA_BOLES)
               if f.lower().endswith(('.jpg', '. jpeg', '.png', '.bmp'))]
    
    if not archivos:
        print(f"\n⚠️ No hay imágenes en '{CARPETA_BOLES}'")
        print(f"   Añade fotos de boles de frutas y ejecuta de nuevo")
        return
    
    print(f"\n📷 {len(archivos)} imágenes encontradas")
    
    # 4. Procesar cada imagen
    for archivo in archivos:
        ruta = os.path.join(CARPETA_BOLES, archivo)
        procesar_imagen_bol(ruta, datos_entrenamiento, mins, maxs)
    
    print("\n" + "=" * 60)
    print("✨ ¡Proceso completado!")
    print(f"📁 Resultados en: '{CARPETA_RESULTADOS}'")
    print("=" * 60)


if __name__ == "__main__": 
    main()