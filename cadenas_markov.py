import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

# ==============================================================================
# PROYECTO 02: ANÁLISIS DEL CICLO DE MANTENIMIENTO DE UNA MÁQUINA
# Cadenas de Markov - 4 Estados (EXTENDIDO A 15 DÍAS)
# ==============================================================================

print("="*80)
print("ANÁLISIS DEL CICLO DE MANTENIMIENTO DE UNA MÁQUINA CON CADENAS DE MARKOV")
print("="*80)
print()

# Crear carpeta para guardar resultados (si no existe)
output_dir = "resultados_cadena_markov"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)
    print(f"✓ Carpeta '{output_dir}' creada para guardar los resultados\n")

# Definición de los estados
estados = {
    1: "Operativa",
    2: "En mantenimiento preventivo",
    3: "En reparación",
    4: "Fuera de servicio"
}

print("ESTADOS DEL SISTEMA:")
for num, desc in estados.items():
    print(f"  Estado {num}: {desc}")
print()

# Matriz de transición P
P = np.array([
    [0.8, 0.1, 0.1, 0.0],  # Desde Estado 1 (Operativa)
    [0.6, 0.3, 0.1, 0.0],  # Desde Estado 2 (Mantenimiento preventivo)
    [0.2, 0.3, 0.4, 0.1],  # Desde Estado 3 (En reparación)
    [0.0, 0.1, 0.4, 0.5]   # Desde Estado 4 (Fuera de servicio)
])

print("MATRIZ DE TRANSICIÓN P:")
print(P)
print()

# Verificar que P es estocástica
print("Verificación de que P es una matriz estocástica:")
sumas_filas = P.sum(axis=1)
print(f"Suma de cada fila: {sumas_filas}")
print(f"¿Todas las filas suman 1? {np.allclose(sumas_filas, 1)}")
print()

# Vector de estado inicial (día 0)
X0 = np.array([1, 0, 0, 0])

print("="*80)
print("SIMULACIÓN PASO A PASO (PRIMEROS 10 DÍAS)")
print("="*80)
print()

# Lista para almacenar todos los estados
historial_estados = [X0]
dias = [0]

# Imprimir estado inicial
print(f"DÍA 0 (Estado inicial):")
print(f"  Vector X(0) = {X0}")
print(f"  Suma de probabilidades = {X0.sum():.6f} ✓")
print()
for i, prob in enumerate(X0, 1):
    if prob > 0:
        print(f"  • Probabilidad de estar en Estado {i} ({estados[i]}): {prob:.4f} ({prob*100:.2f}%)")
print()
print("-"*80)
print()

# Realizar primeras 10 iteraciones
for dia in range(1, 11):
    X_anterior = historial_estados[-1]
    X_nuevo = X_anterior @ P
    
    historial_estados.append(X_nuevo)
    dias.append(dia)
    
    print(f"DÍA {dia}:")
    print(f"  Cálculo: X({dia}) = X({dia-1}) × P")
    print(f"  X({dia-1}) = {X_anterior}")
    print(f"  X({dia}) = {X_nuevo}")
    print(f"  Suma de probabilidades = {X_nuevo.sum():.6f} ✓")
    print()
    print(f"  Distribución de probabilidades:")
    for i, prob in enumerate(X_nuevo, 1):
        print(f"  • Estado {i} ({estados[i]:30s}): {prob:.6f} ({prob*100:.2f}%)")
    print()
    print("-"*80)
    print()

# ==============================================================================
# DEMOSTRACIÓN DEL ESTADO ESTACIONARIO (DÍAS 11-15)
# ==============================================================================

print("="*80)
print("DEMOSTRACIÓN DEL ESTADO ESTACIONARIO (DÍAS 11-15)")
print("="*80)
print()
print("Ahora simularemos 5 días adicionales (días 11-15) para demostrar que")
print("el sistema ha convergido hacia el estado estacionario.")
print()

# Almacenar las diferencias entre días consecutivos
diferencias = []

for dia in range(11, 16):
    X_anterior = historial_estados[-1]
    X_nuevo = X_anterior @ P
    
    # Calcular la diferencia con el día anterior
    diferencia = np.abs(X_nuevo - X_anterior)
    diferencias.append(diferencia)
    
    historial_estados.append(X_nuevo)
    dias.append(dia)
    
    print(f"DÍA {dia}:")
    print(f"  Cálculo: X({dia}) = X({dia-1}) × P")
    print(f"  X({dia}) = {X_nuevo}")
    print(f"  Suma de probabilidades = {X_nuevo.sum():.6f} ✓")
    print()
    print(f"  Distribución de probabilidades:")
    for i, prob in enumerate(X_nuevo, 1):
        print(f"  • Estado {i} ({estados[i]:30s}): {prob:.6f} ({prob*100:.2f}%)")
    print()
    
    # Mostrar el cambio respecto al día anterior
    print(f"  Cambio absoluto respecto al Día {dia-1}:")
    max_cambio = np.max(diferencia)
    for i, diff in enumerate(diferencia, 1):
        print(f"  • Estado {i}: {diff:.8f} ({diff*100:.6f}%)")
    print(f"  📊 Máximo cambio: {max_cambio:.8f} ({max_cambio*100:.6f}%)")
    print()
    print("-"*80)
    print()

# ==============================================================================
# ANÁLISIS DE RESULTADOS ESPECÍFICOS
# ==============================================================================

print("="*80)
print("ANÁLISIS DE RESULTADOS ESPECÍFICOS")
print("="*80)
print()

# Calcular estado estacionario teórico
A = (P.T - np.eye(4))
A[-1] = np.ones(4)
b = np.zeros(4)
b[-1] = 1
estado_estacionario_teorico = np.linalg.solve(A, b)

print("DISTRIBUCIÓN DE PROBABILIDADES EN EL DÍA 5:")
X5 = historial_estados[5]
for i, prob in enumerate(X5, 1):
    print(f"  • Estado {i} ({estados[i]:30s}): {prob:.6f} ({prob*100:.2f}%)")
print()

print("DISTRIBUCIÓN DE PROBABILIDADES EN EL DÍA 10:")
X10 = historial_estados[10]
for i, prob in enumerate(X10, 1):
    print(f"  • Estado {i} ({estados[i]:30s}): {prob:.6f} ({prob*100:.2f}%)")
print()

print("DISTRIBUCIÓN DE PROBABILIDADES EN EL DÍA 15:")
X15 = historial_estados[15]
for i, prob in enumerate(X15, 1):
    print(f"  • Estado {i} ({estados[i]:30s}): {prob:.6f} ({prob*100:.2f}%)")
print()

print("DISTRIBUCIÓN ESTACIONARIA TEÓRICA (A LARGO PLAZO):")
for i, prob in enumerate(estado_estacionario_teorico, 1):
    print(f"  • Estado {i} ({estados[i]:30s}): {prob:.6f} ({prob*100:.2f}%)")
print()

# ==============================================================================
# CREACIÓN DE TABLA RESUMEN
# ==============================================================================

print("="*80)
print("TABLA RESUMEN DE EVOLUCIÓN (15 DÍAS)")
print("="*80)
print()

# Crear DataFrame para mejor visualización
df_evolucion = pd.DataFrame(historial_estados, 
                            columns=['Estado 1\n(Operativa)', 
                                   'Estado 2\n(Mant. Prev.)', 
                                   'Estado 3\n(Reparación)', 
                                   'Estado 4\n(Fuera Serv.)'])
df_evolucion.insert(0, 'Día', dias)

print(df_evolucion.to_string(index=False, float_format=lambda x: f'{x:.8f}'))
print()

# Guardar tabla en CSV
csv_path = os.path.join(output_dir, 'tabla_evolucion_15_dias.csv')
df_evolucion.to_csv(csv_path, index=False)
print(f"✓ Tabla guardada en: {csv_path}")
print()

# Calcular cambios entre días consecutivos para todos los días
todos_cambios = []
for i in range(1, len(historial_estados)):
    cambio = np.max(np.abs(np.array(historial_estados[i]) - np.array(historial_estados[i-1])))
    todos_cambios.append(cambio)

# Crear tabla de cambios
df_cambios = pd.DataFrame({
    'Día': list(range(1, 16)),
    'Cambio Máximo': todos_cambios,
    'Cambio (%)': [c * 100 for c in todos_cambios]
})

csv_cambios_path = os.path.join(output_dir, 'tabla_cambios_convergencia.csv')
df_cambios.to_csv(csv_cambios_path, index=False)
print(f"✓ Tabla de convergencia guardada en: {csv_cambios_path}")
print()

# ==============================================================================
# VISUALIZACIÓN GRÁFICA
# ==============================================================================

print("="*80)
print("Generando gráficas de visualización...")
print("="*80)
print()

plt.style.use('default')
plt.rcParams['font.size'] = 10

# GRÁFICA 1: Evolución completa de 15 días
fig1, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 11))

historial_array = np.array(historial_estados)
colores = ['#2ecc71', '#3498db', '#e74c3c', '#95a5a6']

for i in range(4):
    ax1.plot(dias, historial_array[:, i], marker='o', linewidth=2, 
             label=f'Estado {i+1}: {estados[i+1]}', markersize=5, color=colores[i])

ax1.axhline(y=estado_estacionario_teorico[0], color='red', linestyle='--', 
            alpha=0.5, linewidth=2, label='Estado estacionario (Operativa)')
ax1.axvline(x=10, color='gray', linestyle=':', alpha=0.5, linewidth=1.5)
ax1.text(10.5, 0.95, 'Demostración del\nEstado Estacionario', 
         fontsize=10, color='gray', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
ax1.set_xlabel('Día', fontsize=12, fontweight='bold')
ax1.set_ylabel('Probabilidad', fontsize=12, fontweight='bold')
ax1.set_title('Evolución de la Cadena de Markov - 15 Días (Demostración de Convergencia)', 
              fontsize=14, fontweight='bold', pad=20)
ax1.legend(loc='best', fontsize=9, framealpha=0.9)
ax1.grid(True, alpha=0.3, linestyle='--')
ax1.set_xlim(-0.5, 15.5)
ax1.set_ylim(-0.05, 1.05)

# Gráfica 2: Convergencia (cambios entre días consecutivos)
ax2.semilogy(range(1, 16), todos_cambios, marker='o', linewidth=2, 
             markersize=6, color='#e74c3c', label='Cambio máximo')
ax2.axhline(y=0.001, color='orange', linestyle='--', alpha=0.7, label='Umbral 0.1%')
ax2.axhline(y=0.0001, color='green', linestyle='--', alpha=0.7, label='Umbral 0.01%')
ax2.axvline(x=10, color='gray', linestyle=':', alpha=0.5, linewidth=1.5)
ax2.fill_between([10, 15], 1e-10, 1, alpha=0.1, color='green', label='Zona de convergencia')
ax2.set_xlabel('Día', fontsize=12, fontweight='bold')
ax2.set_ylabel('Cambio Máximo (escala logarítmica)', fontsize=12, fontweight='bold')
ax2.set_title('Velocidad de Convergencia al Estado Estacionario', 
              fontsize=14, fontweight='bold', pad=20)
ax2.legend(fontsize=9, framealpha=0.9)
ax2.grid(True, alpha=0.3, which='both', linestyle='--')
ax2.set_xlim(0.5, 15.5)

plt.tight_layout()
grafica1_path = os.path.join(output_dir, 'evolucion_15_dias_convergencia.png')
plt.savefig(grafica1_path, dpi=300, bbox_inches='tight')
print(f"✓ Gráfica principal guardada en: {grafica1_path}")

# GRÁFICA 2: Comparación en días clave
fig2, ax3 = plt.subplots(figsize=(12, 7))

dias_clave = [0, 5, 10, 15]
labels_dias = ['Día 0\n(Inicial)', 'Día 5', 'Día 10', 'Día 15\n(Estacionario)']
estados_labels = ['Operativa', 'Mant.\nPrev.', 'Reparación', 'Fuera de\nServicio']

x = np.arange(len(estados_labels))
width = 0.18

colores_barras = ['#3498db', '#e67e22', '#9b59b6', '#2ecc71']
for idx, dia in enumerate(dias_clave):
    valores = historial_estados[dia]
    offset = width * (idx - 1.5)
    ax3.bar(x + offset, valores, width, label=labels_dias[idx], 
            alpha=0.85, color=colores_barras[idx])

ax3.set_xlabel('Estado', fontsize=12, fontweight='bold')
ax3.set_ylabel('Probabilidad', fontsize=12, fontweight='bold')
ax3.set_title('Comparación de Distribución en Días Clave (Convergencia al Estado Estacionario)', 
              fontsize=14, fontweight='bold', pad=20)
ax3.set_xticks(x)
ax3.set_xticklabels(estados_labels)
ax3.legend(fontsize=10, framealpha=0.9, loc='upper right')
ax3.grid(True, alpha=0.3, axis='y', linestyle='--')
ax3.set_ylim(0, 1.1)

grafica2_path = os.path.join(output_dir, 'comparacion_dias_clave.png')
plt.savefig(grafica2_path, dpi=300, bbox_inches='tight')
print(f"✓ Gráfica de comparación guardada en: {grafica2_path}")

# GRÁFICA 3: Estado estacionario (gráfica circular)
fig3, ax4 = plt.subplots(figsize=(10, 7))
colores_pie = ['#2ecc71', '#3498db', '#e74c3c', '#95a5a6']
wedges, texts, autotexts = ax4.pie(estado_estacionario_teorico, labels=estados_labels, 
                                     autopct='%1.2f%%', startangle=90,
                                     colors=colores_pie, textprops={'fontsize': 11})
ax4.set_title('Distribución Estacionaria (Largo Plazo)\nDemostrado en el Día 15', 
              fontsize=14, fontweight='bold', pad=20)

for autotext in autotexts:
    autotext.set_color('white')
    autotext.set_fontweight('bold')

grafica3_path = os.path.join(output_dir, 'estado_estacionario.png')
plt.savefig(grafica3_path, dpi=300, bbox_inches='tight')
print(f"✓ Gráfica del estado estacionario guardada en: {grafica3_path}")
print()

plt.close('all')

print("="*80)
print("SIMULACIÓN COMPLETADA EXITOSAMENTE")
print("="*80)
print()
print(f"📁 Todos los archivos se guardaron en la carpeta: '{output_dir}'")
print()
print("Archivos generados:")
print(f"  1. evolucion_15_dias_convergencia.png - Gráfica completa con análisis de convergencia")
print(f"  2. comparacion_dias_clave.png - Comparación días 0, 5, 10 y 15")
print(f"  3. estado_estacionario.png - Distribución estacionaria")
print(f"  4. tabla_evolucion_15_dias.csv - Tabla completa de 15 días")
print(f"  5. tabla_cambios_convergencia.csv - Tabla de análisis de convergencia")
print()