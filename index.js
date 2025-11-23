const express = require('express');
const path = require('path');
const favicon = require('serve-favicon');
const app = express();

const PORT = process.env.PORT || 3000;

app.use('/', express.static(path.join(__dirname, 'public')));
app.use(favicon(path.join(__dirname, 'public', 'img', 'favicon.ico')));

app.listen(PORT, () => {
	console.log(`El servidor se esta ejecutando en el puerto ${PORT}`);
});
