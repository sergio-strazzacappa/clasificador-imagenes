# Clasificador de imagenes

Aplicación que es capaz de clasificar con un porcentaje alto de confianza un conjunto de imágenes entre dos o más clases.

## Dependencias

-   nodejs
-   express
-   serve-favicon

## Uso

-   Clonar el repositorio

    ```bash
    $ git clone https://github.com/sergio-strazzacappa/clasificador-imagenes.git
    $ cd ./clasificador-imagenes
    ```

-   Instalar las dependencias

    ```bash
    $ node install
    ```

-   Ejecutar **index.js**

    ```bash
    $ npm run start
    ```

## Despliegue en Docker

```bash
$ docker build -t clasificador-de-imagenes .
$ docker run -d -p 3000:3000 --name clasificador-de-imagenes clasificador-de-imagenes
```
