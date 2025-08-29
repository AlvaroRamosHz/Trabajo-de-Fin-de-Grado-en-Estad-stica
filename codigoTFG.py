# Código del Trabajo de Fin de Grado en Estadística
# Detección de Zonas Inundadas mediante Redes Neuronales Convolucionales
# Álvaro Ramos Hernández

import os
import cv2
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from torchvision.models.segmentation import FCN_ResNet50_Weights
from torchvision.models.segmentation import DeepLabV3_ResNet50_Weights
from torch.utils.data import TensorDataset, DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.model_selection import train_test_split
from sklearn.model_selection import KFold

# Montar Google Drive para cargar las imágenes y máscaras
from google.colab import drive
drive.mount('/content/drive')

# Rutas de las imágenes y máscaras
dir_img = "/content/drive/MyDrive/tfg_est/datos/imagenes"
dir_masc = "/content/drive/MyDrive/tfg_est/datos/mascaras"

# Dispositivo GPU si está disponible
dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Recorte cuadrado y centrado
def recorte_cuadrado(imagen):
    alto, ancho = imagen.shape[:2]
    lado = min(alto, ancho)
    y_ini = (alto - lado) // 2
    x_ini = (ancho - lado) // 2
    return imagen[y_ini:y_ini+lado, x_ini:x_ini+lado]

# Cargar datos
imagenes = []
mascaras = []

#Tamaño fijo para las imágenes y máscaras
tam_img = (512, 512)

ficheros = sorted([f for f in os.listdir(dir_img) if f.endswith(".jpg") and not f.startswith('.')])

for f in tqdm(ficheros):

    # Obtener rutas
    nombre = os.path.splitext(f)[0]
    ruta_img = os.path.join(dir_img, nombre + ".jpg")
    ruta_masc = os.path.join(dir_masc, nombre + ".png")

    # Cargar imagen y máscara
    img = cv2.imread(ruta_img)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    masc = cv2.imread(ruta_masc, cv2.IMREAD_GRAYSCALE)

    # Recorte cuadrado de imagen y máscara
    img = recorte_cuadrado(img)
    masc = recorte_cuadrado(masc)

    # Resize y normalización entre 0 y 1
    img = cv2.resize(img, tam_img).astype(np.float32) / 255.0
    masc = cv2.resize(masc, tam_img)
    masc = (masc > 127).astype(np.float32)

    imagenes.append(img)
    mascaras.append(masc)

# Cambio de formato para pytorch
imagenes = np.array(imagenes).transpose(0, 3, 1, 2)

# Añadir canal de blanco y negro
mascaras = np.array(mascaras)[:, np.newaxis, :, :]

# Tensores
X_tensor = torch.tensor(imagenes, dtype=torch.float32)
y_tensor = torch.tensor(mascaras, dtype=torch.float32)

# Unir todas las máscaras en un único tensor plano
todas = y_tensor.flatten()

# Contar píxeles de cada clase
total_pixeles = todas.numel()
pixeles_inundados = (todas == 1).sum().item()
pixeles_fondo = (todas == 0).sum().item()

# Calcular proporciones
porcentaje_inundado = (pixeles_inundados / total_pixeles) * 100
porcentaje_fondo = (pixeles_fondo / total_pixeles) * 100

# Resultados
print(f"Total de píxeles: {total_pixeles}")
print(f"Píxeles fondo (0): {pixeles_fondo} ({porcentaje_fondo:.2f}%)")
print(f"Píxeles inundados (1): {pixeles_inundados} ({porcentaje_inundado:.2f}%)")

# Datos
clases = ['Fondo (0)', 'Inundado (1)']
valores = [pixeles_fondo, pixeles_inundados]

# Gráfico de pie
plt.figure(figsize=(6, 6))
plt.pie(valores, labels=clases, autopct='%1.1f%%', startangle=90, colors=['mediumseagreen', 'skyblue'])
plt.title('Proporción de clases en el conjunto de datos')
plt.show()

# Modelo U-NET
class UNet(nn.Module):
    def __init__(self):
        super().__init__()

        # Pasos del encoder
        self.down1 = self.dos_conv(3, 64)
        self.down2 = self.dos_conv(64, 128)
        self.down3 = self.dos_conv(128, 256)
        self.down4 = self.dos_conv(256, 512)

        self.pool = nn.MaxPool2d(2)

        # Cuello de botella
        self.bottom = self.dos_conv(512, 1024)

        # Pasos del decoder
        self.upconv4 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.conv4 = self.dos_conv(1024, 512)

        self.upconv3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.conv3 = self.dos_conv(512, 256)

        self.upconv2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.conv2 = self.dos_conv(256, 128)

        self.upconv1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.conv1 = self.dos_conv(128, 64)

        # Capa final
        self.final_conv = nn.Conv2d(64, 1, kernel_size=1)

    # Doble convolución + ReLu (con padding)
    def dos_conv(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )

    # Secuencia
    def forward(self, x):
        # Encoder
        x1 = self.down1(x)
        x2 = self.down2(self.pool(x1))
        x3 = self.down3(self.pool(x2))
        x4 = self.down4(self.pool(x3))

        # Cuello de botella
        xb = self.bottom(self.pool(x4))

        # Decoder
        u4 = self.upconv4(xb)             # Up-conv
        u4 = torch.cat([u4, x4], dim=1)   # Concatenar skip conections
        u4 = self.conv4(u4)               # Doble convolucion

        u3 = self.upconv3(u4)
        u3 = torch.cat([u3, x3], dim=1)
        u3 = self.conv3(u3)

        u2 = self.upconv2(u3)
        u2 = torch.cat([u2, x2], dim=1)
        u2 = self.conv2(u2)

        u1 = self.upconv1(u2)
        u1 = torch.cat([u1, x1], dim=1)
        u1 = self.conv1(u1)

        # Convolución final
        return self.final_conv(u1)


# Modelo SegNet
class SegNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1):
        super(SegNet, self).__init__()

        self.enc1 = self.conv_block(in_channels, 64)
        self.pool1 = nn.MaxPool2d(2, 2, return_indices=True)

        self.enc2 = self.conv_block(64, 128)
        self.pool2 = nn.MaxPool2d(2, 2, return_indices=True)

        self.enc3 = self.conv_block(128, 256)
        self.pool3 = nn.MaxPool2d(2, 2, return_indices=True)

        self.enc4 = self.conv_block(256, 512)
        self.pool4 = nn.MaxPool2d(2, 2, return_indices=True)

        self.unpool4 = nn.MaxUnpool2d(2, 2)
        self.dec4 = self.conv_block(512, 256)

        self.unpool3 = nn.MaxUnpool2d(2, 2)
        self.dec3 = self.conv_block(256, 128)

        self.unpool2 = nn.MaxUnpool2d(2, 2)
        self.dec2 = self.conv_block(128, 64)

        self.unpool1 = nn.MaxUnpool2d(2, 2)
        self.dec1 = self.conv_block(64, 64)

        self.final = nn.Conv2d(64, out_channels, kernel_size=1)

    def conv_block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x1, ind1 = self.pool1(self.enc1(x))
        x2, ind2 = self.pool2(self.enc2(x1))
        x3, ind3 = self.pool3(self.enc3(x2))
        x4, ind4 = self.pool4(self.enc4(x3))

        x4u = self.unpool4(x4, ind4, output_size=self.enc4(x3).size())
        x4d = self.dec4(x4u)

        x3u = self.unpool3(x4d, ind3, output_size=self.enc3(x2).size())
        x3d = self.dec3(x3u)

        x2u = self.unpool2(x3d, ind2, output_size=self.enc2(x1).size())
        x2d = self.dec2(x2u)

        x1u = self.unpool1(x2d, ind1, output_size=self.enc1(x).size())
        x1d = self.dec1(x1u)

        return self.final(x1d)

# Modelos
def obtener_modelo(nombre, dispositivo):
    if nombre == "fcn":
        modelo = models.segmentation.fcn_resnet50(weights=FCN_ResNet50_Weights.DEFAULT)
        modelo.classifier[4] = nn.Conv2d(512, 1, kernel_size=1)
        return modelo.to(dispositivo)

    elif nombre == "unet":
        return UNet().to(dispositivo)

    elif nombre == "segnet":
        return SegNet().to(dispositivo)

    elif nombre == "deeplab":
        modelo = models.segmentation.deeplabv3_resnet50(weights=DeepLabV3_ResNet50_Weights.DEFAULT)
        modelo.classifier[4] = nn.Conv2d(256, 1, kernel_size=1)
        return modelo.to(dispositivo)

# Métricas de evalución
# Cálculo del PA (Pixel Accuracy)
def calcular_pixel_accuracy(modelo, dataloader):
    modelo.eval()
    total_correctos = 0
    total_pixeles = 0

    with torch.no_grad():
        for xb, yb in dataloader:
            xb, yb = xb.to(dispositivo), yb.to(dispositivo)
            salida = modelo(xb)
            salida = salida["out"] if isinstance(salida, dict) else salida
            preds_bin = (salida > 0.5).float()

            total_correctos += (preds_bin == yb).sum().item()
            total_pixeles += torch.numel(yb)

    accuracy = total_correctos / total_pixeles
    return accuracy

# Cálculo del IoU (Intersection over Union)
def calcular_iou(modelo, dataloader):
    modelo.eval()
    TP = FP = FN = 0

    with torch.no_grad():
        for xb, yb in dataloader:
            xb, yb = xb.to(dispositivo), yb.to(dispositivo)
            salida = modelo(xb)
            salida = salida["out"] if isinstance(salida, dict) else salida
            preds = (salida > 0.5).to(yb.dtype)

            TP += ((preds == 1) & (yb == 1)).sum().item()  # True positives
            FP += ((preds == 1) & (yb == 0)).sum().item()  # False positives
            FN += ((preds == 0) & (yb == 1)).sum().item()  # False negatives

    iou = TP / (TP + FP + FN + 1e-8)
    return iou

# Calculo del Coeficiente de Dice
def calcular_dice(modelo, dataloader):
    modelo.eval()
    interseccion = 0
    positivos_pred = 0
    positivos_real = 0

    with torch.no_grad():
        for xb, yb in dataloader:
            xb, yb = xb.to(dispositivo), yb.to(dispositivo)
            salida = modelo(xb)
            salida = salida["out"] if isinstance(salida, dict) else salida
            preds_bin = (salida > 0.5).float()

            inter = (preds_bin * yb).sum(dim=(1, 2, 3))
            interseccion += inter.sum().item()
            positivos_pred += preds_bin.sum(dim=(1, 2, 3)).sum().item()
            positivos_real += yb.sum(dim=(1, 2, 3)).sum().item()

    dice = (2 * interseccion) / (positivos_pred + positivos_real + 1e-8)
    return dice

k = 4
kf = KFold(n_splits=k, shuffle=True, random_state=1)

metricas_folds = {
    'accuracy': [],
    'iou': [],
    'dice': []
}

# Entrenamiento con K-Fold Cross Validation
for fold, (train_idx, val_idx) in enumerate(kf.split(X_tensor)):
    print(f"Entrenando Fold {fold+1}/{k}")

    # Modelo elegido para este entrenamiento
    modelo = obtener_modelo('deeplab', dispositivo)

    optimizador = torch.optim.Adam(modelo.parameters(), lr=1e-4)
    funcion_p = nn.BCEWithLogitsLoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizador, mode='min', patience=3, factor=0.5)

    # Dividir los datos en entrenamiento y validación
    X_train, X_val = X_tensor[train_idx], X_tensor[val_idx]
    y_train, y_val = y_tensor[train_idx], y_tensor[val_idx]

    # Cargar los datos en DataLoaders
    train_dataset = torch.utils.data.TensorDataset(X_train, y_train)
    val_dataset = torch.utils.data.TensorDataset(X_val, y_val)

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=8, shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=8, shuffle=False)

    # Entrenamiento
    for epoca in range(50):
        modelo.train()
        perdida_total = 0

        for xb, yb in train_loader:
            xb, yb = xb.to(dispositivo), yb.to(dispositivo)

            # Hacer la predicción
            salida = modelo(xb)
            preds = salida["out"] if isinstance(salida, dict) else salida

            # Calcular la pérdida
            perdida = funcion_p(preds, yb)

            # Poner a cero los gradientes
            optimizador.zero_grad()

            # Retropropagar y optimizar
            perdida.backward()
            optimizador.step()

            perdida_total += perdida.item()

        perdida_total /= len(train_loader)
        print(f"Época {epoca+1}, Pérdida: {perdida_total:.4f}")

        # Ajustar el learning rate con el scheduler
        scheduler.step(perdida_total)

    # Validación
    accuracy = calcular_pixel_accuracy(modelo, val_loader)
    iou = calcular_iou(modelo, val_loader)
    dice = calcular_dice(modelo, val_loader)

    # Guardar las métricas
    metricas_folds['accuracy'].append(accuracy)
    metricas_folds['iou'].append(iou)
    metricas_folds['dice'].append(dice)

    print(f"Fold {fold+1} - Pixel Accuracy: {accuracy:.4f}, IoU: {iou:.4f}, Coeficiente Dice: {dice:.4f}")
    torch.cuda.empty_cache()

# Promediar las métricas de los folds
print("\nMétricas promedio de todos los folds:")
print(f"Pixel Accuracy Promedio: {np.mean(metricas_folds['accuracy']):.4f}")
print(f"IoU Promedio: {np.mean(metricas_folds['iou']):.4f}")
print(f"Coeficiente Dice Promedio: {np.mean(metricas_folds['dice']):.4f}")

# Guardar el ultimo modelo en Drive
ruta_modelo = "/content/drive/MyDrive/tfg_est/modelo_deeplab.pth"
torch.save(modelo.state_dict(), ruta_modelo)
print("Modelo guardado en:", ruta_modelo)

# Cargar modelos
ruta_modelo_mejor = "/content/drive/MyDrive/tfg_est/modelo_deeplab.pth"
ruta_modelo_peor = "/content/drive/MyDrive/tfg_est/modelo_unet.pth"

modelo_deeplab = obtener_modelo('deeplab', dispositivo).to(dispositivo)
sd = torch.load(ruta_modelo_mejor, map_location=dispositivo)
modelo_deeplab.load_state_dict(sd, strict=True)

modelo_unet = obtener_modelo('unet', dispositivo).to(dispositivo)
sd = torch.load(ruta_modelo_peor, map_location=dispositivo)
modelo_unet.load_state_dict(sd, strict=True)

# Visualizar resultados
num_muestras = 5
random.seed(0)
indices = random.sample(range(len(X_tensor)), num_muestras)

imgs = X_tensor[indices].to(dispositivo)  # [B,3,H,W] en [0,1]


def probs_1ch(modelo, x):
    out = modelo(x)
    if isinstance(out, dict):
        out = out.get("out", list(out.values())[0])
    if out.shape[1] == 1:
        p = torch.sigmoid(out)
    else:
        p = torch.softmax(out, dim=1)[:, 1:2]
    return p

with torch.inference_mode():
    p_dl = probs_1ch(modelo_deeplab, imgs)
    p_un = probs_1ch(modelo_unet,    imgs)

umbral = 0.5
mask_dl = (p_dl > umbral).float().cpu().numpy()
mask_un = (p_un > umbral).float().cpu().numpy()
imgs_np = imgs.detach().cpu().permute(0,2,3,1).numpy()

# Plot
plt.figure(figsize=(12, num_muestras * 2.2))
for i in range(num_muestras):
    base = i * 3

    plt.subplot(num_muestras, 3, base + 1)
    plt.title("Imagen")
    plt.imshow(imgs_np[i]); plt.axis('off')

    plt.subplot(num_muestras, 3, base + 2)
    plt.title("DeepLab (pred.)")
    plt.imshow(imgs_np[i]); plt.imshow(mask_dl[i][0], cmap='Reds', alpha=0.4); plt.axis('off')

    plt.subplot(num_muestras, 3, base + 3)
    plt.title("UNet (pred.)")
    plt.imshow(imgs_np[i]); plt.imshow(mask_un[i][0], cmap='Reds', alpha=0.4); plt.axis('off')

plt.tight_layout()
plt.show()