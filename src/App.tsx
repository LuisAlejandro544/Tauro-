/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * Componente principal de la aplicación (`App`).
 *
 * Lógica y propósito:
 * Renderiza únicamente una vista limpia y centrada con el mensaje "Hello World"
 * dentro de un contenedor semántico `<main>`, tal como solicitó el usuario.
 */
export default function App() {
  return (
    <main className="min-h-screen flex items-center justify-center bg-slate-950 text-slate-100 p-6">
      <h1 className="text-4xl sm:text-5xl font-semibold tracking-tight">
        Hello World
      </h1>
    </main>
  );
}
