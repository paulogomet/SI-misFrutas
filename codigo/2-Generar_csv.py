"""
MÓDULO 2: EXTRACCIÓN DE CARACTERÍSTICAS Y CREACIÓN DE CSV
Genera el archivo CSV para entrenar en Weka.
"""

import cv2
import numpy as np
import os
import csv
import math

# ============== CONFIGURACIÓN ==============
PATH_DATASET = 'imas_augmented/'
NOMBRE_CSV = 'dataset_frutas.csv'
# ===========================================


def calcular_momentos_hu(contorno):
    """Calcula los 7 momentos de Hu (invariantes a rotación/escala)."""
    M = cv2.moments(contorno)
    if M['m00'] == 0:
        return None, None
    
    hu_moments = cv2.HuMoments(M)
    hu_data = []
    
    for i in range(7):
        valor = hu_moments[i][0]
        if valor != 0:
            # Transformación logarítmica para normalizar
            val = -1 * math.copysign(1.0, valor) * math.log10(abs(valor))
        else:
            val = 0
        hu_data.append(round(val, 6))
    
    return hu_data, M


def calcular_textura(img_gris, mascara):
    """Calcula características de textura."""
    # Laplacian variance (rugosidad)
    laplacian = cv2.Laplacian(img_gris, cv2.CV_64F)
    
    # Aplicar máscara
    if mascara is not None:
        laplacian_masked = cv2.bitwise_and(
            laplacian. astype(np.uint8), 
            laplacian. astype(np.uint8), 
            mask=mascara
        )
        textura = np.var(laplacian_masked[mascara > 0]) if np.any(mascara > 0) else 0
    else:
        textura = np.var(laplacian)
    
    return round(textura, 4)


def extraer_caracteristicas(ruta_img, nombre_clase):
    """
    Extrae todas las características de una imagen.
    Retorna una lista con los valores o None si falla.
    """
    img = cv2.imread(ruta_img)
    if img is None:
        return None
    
    # 1. Preprocesamiento
    img_blur = cv2.GaussianBlur(img, (5, 5), 0)
    
    # 2. Convertir a diferentes espacios de color
    hsv = cv2.cvtColor(img_blur, cv2.COLOR_BGR2HSV)
    gris = cv2.cvtColor(img_blur, cv2.COLOR_BGR2GRAY)
    
    # 3. Segmentación usando saturación (canal S de HSV)
    canal_s = hsv[:, : , 1]
    _, mascara = cv2.threshold(canal_s, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # 4. Limpieza morfológica
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, kernel)
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, kernel)
    
    # 5. Encontrar contornos
    contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contornos:
        return None
    
    # Tomar el contorno más grande (la fruta principal)
    cnt = max(contornos, key=cv2.contourArea)
    
    # 6. Calcular momentos de Hu
    hu_data, M = calcular_momentos_hu(cnt)
    if hu_data is None:
        return None
    
    # 7. Características de forma
    area = M['m00']
    perimetro = cv2.arcLength(cnt, True)
    
    if perimetro == 0:
        return None
    
    # Circularidad:  1. 0 = círculo perfecto
    circularidad = (4 * np.pi * area) / (perimetro ** 2)
    
    # Bounding box
    x, y, w, h = cv2.boundingRect(cnt)
    aspect_ratio = float(w) / h if h > 0 else 0
    
    # Extensión (área del objeto / área del bounding box)
    area_bbox = w * h
    extension = area / area_bbox if area_bbox > 0 else 0
    
    # Solidez (área / área del convex hull)
    hull = cv2.convexHull(cnt)
    area_hull = cv2.contourArea(hull)
    solidez = area / area_hull if area_hull > 0 else 0
    
    # 8. Características de color (usando la máscara)
    media_hsv = cv2.mean(hsv, mask=mascara)
    media_bgr = cv2.mean(img, mask=mascara)
    
    # Desviación estándar de colores
    std_hsv = [0, 0, 0]
    std_bgr = [0, 0, 0]
    
    if np.any(mascara > 0):
        for i in range(3):
            std_hsv[i] = round(np.std(hsv[: , :, i][mascara > 0]), 4)
            std_bgr[i] = round(np.std(img[:, :, i][mascara > 0]), 4)
    
    # 9. Textura
    textura = calcular_textura(gris, mascara)
    
    # 10. Construir fila de características
    fila = [
        # Color HSV (media)
        round(media_hsv[0], 4),  # Hue
        round(media_hsv[1], 4),  # Saturation
        round(media_hsv[2], 4),  # Value
        
        # Color RGB (media)
        round(media_bgr[2], 4),  # R
        round(media_bgr[1], 4),  # G
        round(media_bgr[0], 4),  # B
        
        # Desviación estándar HSV
        std_hsv[0],  # Std Hue
        std_hsv[1],  # Std Saturation
        std_hsv[2],  # Std Value
        
        # Forma
        round(circularidad, 6),
        round(aspect_ratio, 6),
        round(extension, 6),
        round(solidez, 6),
        
        # Textura
        textura,
        
        # Momentos de Hu (7 valores)
        hu_data[0], hu_data[1], hu_data[2], hu_data[3],
        hu_data[4], hu_data[5], hu_data[6],
        
        # Clase
        nombre_clase
    ]
    
    return fila


def main():
    print("=" * 60)
    print("📊 MÓDULO 2: EXTRACCIÓN DE CARACTERÍSTICAS")
    print("=" * 60)
    
    if not os.path.exists(PATH_DATASET):
        print(f"❌ Error: No existe la carpeta '{PATH_DATASET}'")
        print(f"   Ejecuta primero el Módulo 1 (Data Augmentation)")
        return
    
    # Header del CSV
    header = [
        'Mean_Hue', 'Mean_Sat', 'Mean_Val',
        'Mean_R', 'Mean_G', 'Mean_B',
        'Std_Hue', 'Std_Sat', 'Std_Val',
        'Circularidad', 'Aspect_Ratio', 'Extension', 'Solidez',
        'Textura',
        'Hu1', 'Hu2', 'Hu3', 'Hu4', 'Hu5', 'Hu6', 'Hu7',
        'clase'
    ]
    
    datos = []
    clases_encontradas = {}
    errores = 0
    
    # Recorrer cada clase
    for nombre_clase in os. listdir(PATH_DATASET):
        ruta_clase = os.path.join(PATH_DATASET, nombre_clase)
        
        if os.path.isdir(ruta_clase):
            print(f"\n📁 Procesando clase: {nombre_clase}")
            clases_encontradas[nombre_clase] = 0
            
            archivos = [f for f in os.listdir(ruta_clase) 
                       if f.lower().endswith(('.jpg', '.jpeg', '.png', '. bmp'))]
            
            for archivo in archivos:
                ruta_img = os.path.join(ruta_clase, archivo)
                
                try: 
                    fila = extraer_caracteristicas(ruta_img, nombre_clase)
                    if fila: 
                        datos.append(fila)
                        clases_encontradas[nombre_clase] += 1
                    else:
                        errores += 1
                except Exception as e:
                    errores += 1
            
            print(f"   ✅ {clases_encontradas[nombre_clase]} imágenes procesadas")
    
    # Guardar CSV
    with open(NOMBRE_CSV, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(datos)
    
    print("\n" + "=" * 60)
    print("📊 RESUMEN:")
    print(f"   Total de muestras: {len(datos)}")
    print(f"   Errores/omitidas: {errores}")
    print(f"\n   Distribución por clase:")
    for clase, cantidad in clases_encontradas.items():
        print(f"      - {clase}: {cantidad}")
    print(f"\n📁 CSV guardado como: '{NOMBRE_CSV}'")
    print("=" * 60)
    print("\n🎯 SIGUIENTE PASO:  Abre este CSV en Weka")


if __name__ == "__main__":
    main()