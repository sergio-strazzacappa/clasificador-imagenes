const express = require('express');
const path = require('path')
const app = express();
const port = 3000;

// sirve el index.html
app.use(express.static(path.join(__dirname)));

app.get('/', (req, res) => {
	res.send('Servidor iniciado exitosamente');
});

app.listen(port, () => {
	console.log(`El servidor se esta ejecutando en el puerto ${port}`);
});
