import numpy as np
from PIL import Image

# --- Breve explicação sobre como usar o programa ---
#
# Para rodar este programa:
# 1. Certifique-se de ter as bibliotecas 'numpy' e 'Pillow' instaladas.
#    Se não as tiver, instale via pip:
#    pip install numpy Pillow
# 2. Salve este código em um arquivo Python (ex: ray_tracer.py).
# 3. Execute o arquivo a partir do terminal:
#    python ray_tracer.py
#
# O programa irá gerar duas imagens PNG na mesma pasta:
# - 'render_esferas_torus_1.png' (apenas uma esfera)
# - 'render_esferas_torus_2.png' (apenas um torus)
#
# Você pode ajustar os parâmetros de renderização (largura, altura, profundidade máxima de recursão)
# e a cena (objetos, luzes, câmera) diretamente no código, na função 'main()'.
# A renderização pode levar alguns minutos dependendo da complexidade da cena e da resolução.
#
# --- Fim da explicação ---


# --- Definições de Classes e Funções Auxiliares ---

class Vector3(np.ndarray):
    """
    Classe para representar vetores 3D, herdando de numpy.ndarray.
    Facilita operações vetoriais.
    """
    def __new__(cls, x, y, z):
        obj = np.asarray([x, y, z], dtype=np.float64).view(cls)
        return obj

    def dot(self, other):
        return np.dot(self, other)

    def normalize(self):
        norm = np.linalg.norm(self)
        return self / norm if norm != 0 else self

    def cross(self, other):
        return np.cross(other)

    def length(self):
        return np.linalg.norm(self)

    def __str__(self):
        return f"({self[0]:.2f}, {self[1]:.2f}, {self[2]:.2f})"

class Material:
    """
    Define as propriedades de material de um objeto para iluminação.
    """
    def __init__(self, color, ambient, diffuse, specular, shininess, reflectivity=0.0, refractivity=0.0, ior=1.0):
        self.color = Vector3(color[0], color[1], color[2])
        self.ambient = ambient
        self.diffuses = diffuse # This was the typo, corrected below
        self.diffuse = diffuse # Corrected line
        self.specular = specular
        self.shininess = shininess
        self.reflectivity = reflectivity  # 0.0 (não reflexivo) a 1.0 (espelho)
        self.refractivity = refractivity  # 0.0 (opaco) a 1.0 (transparente)
        self.ior = ior                    # Índice de refração (ex: 1.0 para ar, 1.33 para água)

class Light:
    """
    Define uma fonte de luz pontual.
    """
    def __init__(self, position, color):
        self.position = Vector3(position[0], position[1], position[2])
        self.color = Vector3(color[0], color[1], color[2])

class Object:
    """
    Classe base abstrata para objetos na cena.
    """
    def intersect(self, ray_origin, ray_direction):
        """Retorna (t, objeto) se houver interseção, caso contrário None."""
        raise NotImplementedError

    def get_normal(self, point):
        """Retorna o vetor normal na superfície em um dado ponto."""
        raise NotImplementedError

# --- Implementação de Geometrias ---

class Sphere(Object):
    """
    Representa uma esfera.
    """
    def __init__(self, center, radius, material):
        self.center = Vector3(center[0], center[1], center[2])
        self.radius = radius
        self.material = material

    def intersect(self, ray_origin, ray_direction):
        oc = ray_origin - self.center
        a = ray_direction.dot(ray_direction)
        b = 2.0 * oc.dot(ray_direction)
        c = oc.dot(oc) - self.radius**2
        discriminant = b*b - 4*a*c

        if discriminant < 0:
            return None
        else:
            t1 = (-b - np.sqrt(discriminant)) / (2.0 * a)
            t2 = (-b + np.sqrt(discriminant)) / (2.0 * a)

            if t1 > 1e-6: # Evita auto-interseção e interseções atrás da origem do raio
                return t1, self
            elif t2 > 1e-6:
                return t2, self
            return None

    def get_normal(self, point):
        return (point - self.center).normalize()

class Torus(Object):
    """
    Representa um Torus (anel).
    Assumido centrado na origem e alinhado com o eixo Y.
    """
    def __init__(self, center, major_radius, minor_radius, material):
        self.center = Vector3(center[0], center[1], center[2])
        self.R = major_radius  # Raio maior (do centro ao centro do tubo)
        self.r = minor_radius  # Raio menor (raio do tubo)
        self.material = material

    def intersect(self, ray_origin, ray_direction):
        # Transforma o raio para o espaço local do torus (centrado na origem)
        O = ray_origin - self.center
        D = ray_direction.normalize() # Garante que a direção é unitária

        # Termos auxiliares
        Ox, Oy, Oz = O[0], O[1], O[2]
        Dx, Dy, Dz = D[0], D[1], D[2]
        R_sq = self.R**2
        r_sq = self.r**2

        # Coeficientes da equação quártica
        sum_O_sq = O.dot(O)
        dot_OD = O.dot(D)

        a = D.dot(D)
        b = 2 * O.dot(D)
        c = O.dot(O)

        # Termos para a equação quártica
        s = O.dot(O) + self.R**2 - self.r**2
        g = 2 * O.dot(D)
        h = D.dot(D) # Should be 1 if D is normalized

        k1 = O[0]**2 + O[2]**2
        k2 = 2 * (O[0] * D[0] + O[2] * D[2])
        k3 = D[0]**2 + D[2]**2

        # Coeficientes da quártica At^4 + Bt^3 + Ct^2 + Dt + E = 0
        A = h**2
        B = 2 * h * g
        C = g**2 + 2 * h * s - 4 * self.R**2 * k3
        D = 2 * g * s - 4 * self.R**2 * k2
        E = s**2 - 4 * self.R**2 * k1

        coeffs = [A, B, C, D, E]
        
        # Encontra as raízes do polinômio quártico
        roots = np.roots(coeffs)
        
        t_values = []
        for root in roots:
            if np.isreal(root) and root.real > 1e-6: # Apenas raízes reais e positivas
                t_values.append(root.real)

        if not t_values:
            return None
        
        # Retorna a menor raiz positiva
        t_closest = min(t_values)
        return t_closest, self

    def get_normal(self, point):
        # Normal para um torus centrado na origem, alinhado com o eixo Y
        # Equação implícita: F(x,y,z) = (x^2 + y^2 + z^2 + R^2 - r^2)^2 - 4R^2(x^2 + z^2) = 0
        # O gradiente de F dá o vetor normal: (dF/dx, dF/dy, dF/dz)

        x, y, z = point[0], point[1], point[2]
        R_sq = self.R**2
        r_sq = self.r**2

        # Termo comum: 2 * (x**2 + y**2 + z**2 + R_sq - r_sq)
        common_term = 2 * (x**2 + y**2 + z**2 + R_sq - r_sq)

        # Derivadas parciais
        dx = common_term * (2*x) - 4 * R_sq * (2*x)
        dy = common_term * (2*y)
        dz = common_term * (2*z) - 4 * R_sq * (2*z)

        normal = Vector3(dx, dy, dz).normalize()
        return normal

# --- Funções de Ray Tracing ---

def phong_illumination(point, normal, ray_direction, material, lights, objects, max_depth, current_depth):
    """
    Calcula a cor de um ponto usando o modelo de iluminação Phong,
    incluindo sombras, reflexão e refração.
    """
    color = Vector3(0, 0, 0)
    
    # Componente Ambiente
    color += material.color * material.ambient

    for light in lights:
        light_direction = (light.position - point).normalize()
        
        # Teste de Sombra
        shadow_ray_origin = point + normal * 1e-4 # Pequeno offset para evitar auto-interseção
        shadow_intersection = find_closest_intersection(shadow_ray_origin, light_direction, objects)
        
        is_in_shadow = False
        if shadow_intersection:
            t_shadow, _ = shadow_intersection
            # Verifica se a interseção está entre o ponto e a luz
            if t_shadow < (light.position - point).length():
                is_in_shadow = True

        if not is_in_shadow:
            # Componente Difusa
            diffuse_intensity = max(0, normal.dot(light_direction))
            color += material.color * material.diffuse * diffuse_intensity * light.color # Corrected 'diffuses' to 'diffuse'

            # Componente Especular
            reflection_direction = reflect(light_direction, normal)
            specular_intensity = max(0, reflection_direction.dot(-ray_direction))**material.shininess
            color += light.color * material.specular * specular_intensity
    
    # Reflexão
    if material.reflectivity > 1e-6 and current_depth < max_depth:
        reflection_ray_direction = reflect(ray_direction, normal)
        reflection_ray_origin = point + normal * 1e-4 # Offset
        reflected_color = trace_ray(reflection_ray_origin, reflection_ray_direction, objects, lights, max_depth, current_depth + 1)
        color += reflected_color * material.reflectivity

    # Refração
    if material.refractivity > 1e-6 and current_depth < max_depth:
        # Assumindo que o raio está vindo do ar (IOR=1.0) para o objeto
        n1 = 1.0 # IOR do meio de origem (ar)
        n2 = material.ior # IOR do objeto
        
        # Verifica se o raio está entrando ou saindo do objeto
        cos_theta_i = -ray_direction.dot(normal)
        if cos_theta_i < 0: # Raio está saindo do objeto
            normal = -normal
            n1, n2 = n2, n1 # Troca os índices de refração
            cos_theta_i = -ray_direction.dot(normal) # Recalcula com a normal invertida
        
        refracted_direction = refract(ray_direction, normal, n1, n2)
        
        if refracted_direction is not None: # Se não houver reflexão interna total
            refraction_ray_origin = point - normal * 1e-4 # Offset para dentro do objeto
            refracted_color = trace_ray(refraction_ray_origin, refracted_direction, objects, lights, max_depth, current_depth + 1)
            color += refracted_color * material.refractivity
        else: # Se houver reflexão interna total, trata como 100% reflexivo
            reflection_ray_direction = reflect(ray_direction, normal)
            reflection_ray_origin = point + normal * 1e-4
            reflected_color = trace_ray(reflection_ray_origin, reflection_ray_direction, objects, lights, max_depth, current_depth + 1)
            color += reflected_color * material.refractivity # Usa refractivity para ponderar a reflexão

    return np.clip(color, 0, 1) # Garante que os valores de cor estejam entre 0 e 1

def reflect(incident_direction, normal):
    """Calcula o vetor de reflexão."""
    return incident_direction - 2 * incident_direction.dot(normal) * normal

def refract(incident_direction, normal, n1, n2):
    """
    Calcula o vetor de refração usando a Lei de Snell.
    Retorna None se houver reflexão interna total.
    """
    eta = n1 / n2
    cos_theta_i = -incident_direction.dot(normal)
    
    # Termo dentro da raiz quadrada da Lei de Snell
    k = 1 - eta**2 * (1 - cos_theta_i**2)
    
    if k < 0: # Reflexão interna total
        return None
    
    return (eta * incident_direction + (eta * cos_theta_i - np.sqrt(k)) * normal).normalize()


def find_closest_intersection(ray_origin, ray_direction, objects):
    """
    Encontra a interseção mais próxima do raio com qualquer objeto na cena.
    Retorna (t_min, objeto_intersecionado) ou None.
    """
    min_t = float('inf')
    closest_object = None

    for obj in objects:
        intersection_result = obj.intersect(ray_origin, ray_direction)
        if intersection_result:
            t, intersected_obj = intersection_result
            if t < min_t:
                min_t = t
                closest_object = intersected_obj
    
    if closest_object:
        return min_t, closest_object
    return None

def trace_ray(ray_origin, ray_direction, objects, lights, max_depth, current_depth=0):
    """
    Função principal de traçado de raios recursiva.
    """
    intersection_data = find_closest_intersection(ray_origin, ray_direction, objects)

    if intersection_data is None:
        return Vector3(0.1, 0.1, 0.1) # Cor de fundo (quase preto)

    t, obj = intersection_data
    intersection_point = ray_origin + ray_direction * t
    normal = obj.get_normal(intersection_point)
    
    # Garante que a normal aponta para fora do objeto em relação ao raio incidente
    if normal.dot(ray_direction) > 0:
        normal = -normal

    return phong_illumination(intersection_point, normal, ray_direction, obj.material, lights, objects, max_depth, current_depth)

# --- Configuração da Cena e Renderização ---

def main():
    # Parâmetros da Imagem
    width, height = 800, 600
    aspect_ratio = float(width) / height
    
    # Parâmetros da Câmera
    camera_pos = Vector3(0, 0, -5)
    viewport_width = 2.0
    viewport_height = viewport_width / aspect_ratio
    
    # Profundidade máxima de recursão para reflexão/refração
    max_recursion_depth = 3

    # Materiais
    red_matte = Material(color=(1.0, 0.0, 0.0), ambient=0.1, diffuse=0.7, specular=0.2, shininess=32)
    blue_glossy = Material(color=(0.0, 0.0, 1.0), ambient=0.1, diffuse=0.6, specular=0.8, shininess=128, reflectivity=0.4)
    green_transparent = Material(color=(0.0, 1.0, 0.0), ambient=0.1, diffuse=0.5, specular=0.5, shininess=64, refractivity=0.8, ior=1.5) # Vidro
    gold_reflective = Material(color=(0.8, 0.7, 0.0), ambient=0.1, diffuse=0.6, specular=0.9, shininess=256, reflectivity=0.9)
    silver_reflective = Material(color=(0.7, 0.7, 0.7), ambient=0.1, diffuse=0.5, specular=0.9, shininess=200, reflectivity=0.8)
    cyan_matte = Material(color=(0.0, 1.0, 1.0), ambient=0.1, diffuse=0.7, specular=0.2, shininess=32)
    magenta_transparent = Material(color=(1.0, 0.0, 1.0), ambient=0.1, diffuse=0.5, specular=0.5, shininess=64, refractivity=0.9, ior=1.33) # Água
    
    # Novo material branco brilhante para o torus
    white_glossy = Material(color=(1.0, 1.0, 1.0), ambient=0.1, diffuse=0.7, specular=0.9, shininess=200, reflectivity=0.1)


    # --- Cena 1: Apenas uma Esfera (vermelha) ---
    objects1 = [
        Sphere(center=(0, -10004, 0), radius=10000, material=silver_reflective), # Chão
        Sphere(center=(0, 0, 0), radius=0.5, material=red_matte) # Esfera centralizada
    ]
    lights1 = [
        Light(position=(-5, 5, -10), color=(1.0, 1.0, 1.0))
    ]
    render_scene(width, height, camera_pos, viewport_width, viewport_height, objects1, lights1, max_recursion_depth, "render_esferas_torus_1.png")

    # --- Cena 2: Apenas um Torus (vermelho) com ângulo ajustado e encaixado na imagem ---
    camera_pos_torus = Vector3(0.0, 1.0, -3.0) 
    
    objects2 = [
        Sphere(center=(0, -10004, 0), radius=10000, material=silver_reflective), # Chão
        Torus(center=(0, 0, 0), major_radius=0.7, minor_radius=0.2, material=red_matte) # Torus centralizado
    ]
    lights2 = [
        Light(position=(-2, 3, -5), color=(1.2, 1.2, 1.2)), # Luz principal do topo-esquerda
        Light(position=(2, -2, -5), color=(0.2, 0.2, 0.2)) # Luz de preenchimento do lado oposto
    ]
    render_scene(width, height, camera_pos_torus, viewport_width, viewport_height, objects2, lights2, max_recursion_depth, "render_esferas_torus_2.png")


def render_scene(width, height, camera_pos, viewport_width, viewport_height, objects, lights, max_recursion_depth, output_filename):
    """
    Função para renderizar uma cena e salvar a imagem.
    """
    image_array = np.zeros((height, width, 3), dtype=np.uint8)

    print(f"Renderizando {output_filename} ({width}x{height})...")

    # Loop pelos pixels da imagem
    for y in range(height):
        for x in range(width):
            # Mapeia as coordenadas do pixel para o espaço do viewport
            vx = (x / width - 0.5) * viewport_width
            vy = (0.5 - y / height) * viewport_height # Inverte Y para origem no canto inferior esquerdo
            
            # Direção do raio do olho para o pixel
            ray_direction = Vector3(vx, vy, 0) - camera_pos
            ray_direction = ray_direction.normalize()
            
            # Traça o raio e obtém a cor
            color = trace_ray(camera_pos, ray_direction, objects, lights, max_recursion_depth)
            
            # Converte a cor (0-1) para 0-255 e armazena no array da imagem
            image_array[y, x] = (color * 255).astype(np.uint8)
        
        # Opcional: printa o progresso
        if (y + 1) % (height // 10) == 0:
            print(f"Progresso: {((y + 1) / height * 100):.1f}%")

    # Salva a imagem
    img = Image.fromarray(image_array, 'RGB')
    img.save(output_filename)
    print(f"Imagem '{output_filename}' salva com sucesso!")

if __name__ == "__main__":
    main()
