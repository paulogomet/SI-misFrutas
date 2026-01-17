"""
MÓDULO 1: DATA AUGMENTATION
Multiplica tus imágenes de entrenamiento aplicando transformaciones. 
"""

import cv2
import os
import numpy as np

# ============== CONFIGURACIÓN ==============
INPUT_FOLDER = 'imas/'
OUTPUT_FOLDER = 'imas_augmented/'
# ===========================================

def crear_carpeta(ruta):
    if not os.path.exists(ruta):
        os.makedirs(ruta)

def aplicar_augmentation(img, nombre_base, ruta_salida):
    """
    Aplica múltiples transformaciones a una imagen. 
    Retorna el número de imágenes generadas. 
    """
    contador = 0
    safe_base = nombre_base.replace(" ", "_")
    
    # 1. Original
    cv2.imwrite(os.path.join(ruta_salida, f"{safe_base}_original.jpg"), img)
    contador += 1
    
    # 2. Flip Horizontal
    img_flip_h = cv2.flip(img, 1)
    cv2.imwrite(os.path. join(ruta_salida, f"{safe_base}_flip_h.jpg"), img_flip_h)
    contador += 1
    
    # 3. Flip Vertical
    img_flip_v = cv2.flip(img, 0)
    cv2.imwrite(os.path.join(ruta_salida, f"{safe_base}_flip_v.jpg"), img_flip_v)
    contador += 1
    
    # 4. Rotación 90°
    img_rot90 = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    cv2.imwrite(os.path.join(ruta_salida, f"{safe_base}_rot90.jpg"), img_rot90)
    contador += 1
    
    # 5. Rotación 180°
    img_rot180 = cv2.rotate(img, cv2.ROTATE_180)
    cv2.imwrite(os.path.join(ruta_salida, f"{safe_base}_rot180.jpg"), img_rot180)
    contador += 1
    
    # 6. Rotación 270°
    img_rot270 = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    cv2.imwrite(os.path.join(ruta_salida, f"{safe_base}_rot270.jpg"), img_rot270)
    contador += 1
    
    # 7. Aumentar brillo
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    v_bright = cv2.add(v, 50)
    img_bright = cv2.cvtColor(cv2.merge([h, s, v_bright]), cv2.COLOR_HSV2BGR)
    cv2.imwrite(os.path.join(ruta_salida, f"{safe_base}_bright.jpg"), img_bright)
    contador += 1
    
    # 8. Reducir brillo
    v_dark = cv2.subtract(v, 50)
    img_dark = cv2.cvtColor(cv2.merge([h, s, v_dark]), cv2.COLOR_HSV2BGR)
    cv2.imwrite(os.path.join(ruta_salida, f"{safe_base}_dark.jpg"), img_dark)
    contador += 1
    
    # 9. Aumentar saturación
    s_high = cv2.add(s, 50)
    img_sat_high = cv2.cvtColor(cv2.merge([h, s_high, v]), cv2.COLOR_HSV2BGR)
    cv2.imwrite(os.path.join(ruta_salida, f"{safe_base}_sat_high.jpg"), img_sat_high)
    contador += 1
    
    # 10. Reducir saturación
    s_low = cv2.subtract(s, 30)
    img_sat_low = cv2.cvtColor(cv2.merge([h, s_low, v]), cv2.COLOR_HSV2BGR)
    cv2.imwrite(os.path.join(ruta_salida, f"{safe_base}_sat_low.jpg"), img_sat_low)
    contador += 1
    
    # 11. Zoom (recortar centro y redimensionar)
    h_img, w_img = img.shape[:2]
    margen = int(min(h_img, w_img) * 0.1)
    img_zoom = img[margen:h_img-margen, margen:w_img-margen]
    img_zoom = cv2.resize(img_zoom, (w_img, h_img))
    cv2.imwrite(os.path.join(ruta_salida, f"{safe_base}_zoom.jpg"), img_zoom)
    contador += 1
    
    # 12. Ruido gaussiano leve
    ruido = np.random.normal(0, 10, img.shape).astype(np.uint8)
    img_ruido = cv2.add(img, ruido)
    cv2.imwrite(os.path.join(ruta_salida, f"{safe_base}_noise.jpg"), img_ruido)
    contador += 1
    
    return contador


def main():
    print("=" * 60)
    print("🖼️  MÓDULO 1: DATA AUGMENTATION")
    print("=" * 60)
    
    crear_carpeta(OUTPUT_FOLDER)
    
    if not os.path.exists(INPUT_FOLDER):
        print(f"❌ Error: No existe la carpeta '{INPUT_FOLDER}'")
        print(f"   Crea la carpeta y añade subcarpetas con fotos de cada fruta")
        return
    
    total_originales = 0
    total_generadas = 0
    
    # Recorrer cada clase de fruta
    for nombre_clase in os.listdir(INPUT_FOLDER):
        ruta_clase_entrada = os.path.join(INPUT_FOLDER, nombre_clase)
        ruta_clase_salida = os.path.join(OUTPUT_FOLDER, nombre_clase)
        
        if os.path.isdir(ruta_clase_entrada):
            crear_carpeta(ruta_clase_salida)
            print(f"\n📁 Procesando clase: {nombre_clase}")
            
            archivos = [f for f in os.listdir(ruta_clase_entrada) 
                       if os.path.isfile(os.path.join(ruta_clase_entrada, f)) and f.lower().strip().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'))]
            
            for archivo in archivos:
                ruta_img = os.path.join(ruta_clase_entrada, archivo)
                img = cv2.imread(ruta_img)
                
                if img is None:
                    print(f"   ⚠️ No se pudo leer: {archivo}")
                    continue
                
                nombre_base = os.path.splitext(archivo)[0]
                generadas = aplicar_augmentation(img, nombre_base, ruta_clase_salida)
                
                total_originales += 1
                total_generadas += generadas
            
            print(f"   ✅ {len(archivos)} imágenes procesadas")
    
    print("\n" + "=" * 60)
    print("📊 RESUMEN:")
    print(f"   Imágenes originales: {total_originales}")
    print(f"   Imágenes generadas:   {total_generadas}")
    print(f"   Factor de multiplicación: x{total_generadas // max(1, total_originales)}")
    print(f"\n📁 Resultado guardado en: '{OUTPUT_FOLDER}'")
    print("=" * 60)


if __name__ == "__main__": 
    main()