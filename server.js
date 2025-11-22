const express = require('express');
const path = require('path');
const favicon = require('serve-favicon');
const app = express();
const port = 3000;

app.use('/src', express.static(path.join(__dirname, 'src/')));
app.use('/img', express.static(path.join(__dirname, 'img/')));
app.use(favicon(path.join(__dirname, 'img', 'favicon.ico')));

app.get('/', (req, res) => {
	res.sendFile(path.join(__dirname, 'src', 'index.html'));
});

app.listen(port, () => {
	console.log(`El servidor se esta ejecutando en el puerto ${port}`);
});
